from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
RELEASE = REVISION / "release"

PRIVATE_SOURCE_FILES = [
    ROOT / "historical_source" / "1-cleaning-data.py",
    ROOT / "historical_source" / "2-generate-documents.py",
    ROOT / "historical_source" / "3-send-batches.py",
    ROOT / "historical_source" / "4-retrieve-batches.py",
    ROOT / "historical_source" / "5-create-FAISS-vectors.py",
    ROOT / "historical_source" / "6-query.py",
    ROOT / "historical_source" / "7-multiquery.py",
    ROOT / "generation_filter_efficiency_experiment.py",
]

PUBLIC_ANALYSIS_FILES = [
    "dataset_characterization.py",
    "expert_mapped_analysis.py",
    "extract_historical_rankings.py",
    "finalize_adjudicated_qrels.py",
    "generation_baseline_reanalysis.py",
    "human_no_input_analysis.py",
    "open_source_embedding_baseline.py",
    "prepare_annotation_pool.py",
    "prepare_final_retrieval_results.py",
    "recompute_retrieval_metrics_release.py",
    "replace_annotation_query.py",
    "reproduce_release.py",
    "prepare_sanitized_release.py",
    "retrieval_baselines_local.py",
    "score_author_qrels.py",
    "summarize_retrieval_no_input.py",
]

PUBLIC_DATA_FILES = [
    "expert_anonymized_mapped.csv",
    "expert_query_catalog.csv",
    "historical_queries_from_logs.csv",
    "final_relevance_qrels.csv",
    "query_scenarios_original_and_expanded.csv",
    "query_scenarios_retrieval_annotation.csv",
    "student_anonymized_complete_180.csv",
    "student_anonymized_complete_179_sensitivity.csv",
]

PUBLIC_RESULT_FILES = [
    "dataset_characterization.json",
    "dataset_tld_distribution.csv",
    "expert_adjusted_means_ordinal.csv",
    "expert_adjusted_means_relevance.csv",
    "expert_adjusted_means_variety.csv",
    "expert_data_validation.json",
    "expert_descriptives_by_method.csv",
    "expert_descriptives_by_query_method.csv",
    "expert_gee_models.json",
    "expert_krippendorff_alpha.csv",
    "expert_llama_3_2_1b_focus.json",
    "expert_pairwise_ordinal.csv",
    "expert_pairwise_relevance.csv",
    "expert_pairwise_variety.csv",
    "expert_preference_tie_aware_pairwise.csv",
    "expert_query_counts.csv",
    "generation_and_embedding_cost_audit.json",
    "generation_baseline_candidate_flow.csv",
    "generation_baseline_cost_and_probability.csv",
    "generation_baseline_hit_evidence.csv",
    "generation_baseline_reanalysis.json",
    "historical_complete_cosine_top100.csv",
    "historical_final_recommendation_lists.csv",
    "historical_rankings_summary.json",
    "historical_reranking_membership_validation.csv",
    "objective_diversity_existing_lists.csv",
    "objective_diversity_existing_summary.csv",
    "annotation_query_replacement_manifest.json",
    "annotation_query_replacement_openai_usage.json",
    "adjudication_finalization_summary.json",
    "assessor_rating_agreement.json",
    "final_retrieval_results_summary.json",
    "retrieval_annotation_bge_depth_lambda_sensitivity.csv",
    "retrieval_annotation_bge_rankings_top200.csv",
    "retrieval_annotation_bm25_rankings_top200.csv",
    "retrieval_annotation_openai_complete_top100.csv",
    "retrieval_bge_depth_lambda_sensitivity.csv",
    "retrieval_bge_depth_lambda_summary.csv",
    "retrieval_bge_depth_top10_stability.csv",
    "retrieval_bge_depth_top10_stability_summary.csv",
    "retrieval_bge_open_source_metadata.json",
    "retrieval_bge_open_source_rankings_top200.csv",
    "retrieval_bm25_rankings_top200.csv",
    "retrieval_bm25_summary.json",
    "retrieval_bm25_top10_overlap.csv",
    "retrieval_condition_top10_overlap.csv",
    "retrieval_condition_top10_overlap_summary.csv",
    "retrieval_depth_sensitivity_table.csv",
    "retrieval_key_pairwise_comparisons_table.csv",
    "retrieval_lambda_sensitivity_table.csv",
    "retrieval_metrics_baseline_pairwise.csv",
    "retrieval_metrics_by_query.csv",
    "retrieval_metrics_summary.csv",
    "retrieval_no_input_summary.json",
    "retrieval_primary_baselines_table.csv",
    "student_descriptives_deduplicated_179_sensitivity.csv",
    "student_descriptives_inclusive_180.csv",
    "student_pairwise_deduplicated_179_sensitivity.csv",
    "student_pairwise_inclusive_180.csv",
]

MIT_LICENSE = """MIT License

Copyright (c) 2026 Milutin Pavicevic and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def safe_recreate_release() -> None:
    resolved = RELEASE.resolve()
    if resolved.parent != REVISION.resolve() or resolved.name != "release":
        raise RuntimeError(f"Refusing to replace unexpected path: {resolved}")
    if resolved.exists():
        def remove_readonly(function, path, _excinfo):
            os.chmod(path, stat.S_IWRITE)
            function(path)

        shutil.rmtree(resolved, onexc=remove_readonly)
    resolved.mkdir(parents=True)


def copy_file(source: Path, destination: Path, required: bool = True) -> bool:
    if not source.exists():
        if required:
            raise FileNotFoundError(source)
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return True


def private_record(path: Path, reason: str) -> dict:
    return {
        "source": relative(path),
        "status": "private/hash only",
        "reason": reason,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def write_description_corpus(sample_path: Path, output_path: Path) -> dict:
    names = []
    with sample_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            names.append(str(row["domain"]).strip())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    found = 0
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["domain_name", "generated_description"])
        for name in names:
            source = ROOT / "historical_source" / "domains" / f"{name}.txt"
            if not source.exists():
                continue
            text = source.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            if lines and lines[0].strip().casefold() == name.casefold():
                text = "\n".join(lines[1:]).strip()
            writer.writerow([name, text])
            found += 1
    return {"sample_names": len(names), "descriptions_written": found}


def write_readme(sample_released: bool, qrels_released: bool) -> None:
    sample_note = (
        "The 30,000-name sample and its generated descriptions are included."
        if sample_released
        else "The 30,000-name sample and generated descriptions are withheld until redistribution rights are confirmed; their checksums are recorded in private_artifact_hashes.json."
    )
    qrels_note = (
        "Final candidate-level relevance judgments and retrieval metrics are included."
        if qrels_released
        else "Final candidate-level relevance judgments are not yet included because the two independent assessments are still in progress."
    )
    (RELEASE / "README.md").write_text(
        "# Domain Name Recommender Reproduction Package\n\n"
        "This staging package contains only the code, de-identified data, prompts, settings, and derived results authorized for public release. Original development scripts, raw debug logs, credentials, questionnaire scans, and the 697,291-name marketplace inventory are not included.\n\n"
        "## Current Scope\n\n"
        f"- {sample_note}\n"
        f"- {qrels_note}\n"
        "- The full marketplace inventory remains private. Its row count and SHA-256 checksum are provided so the source used for matching can be identified without redistribution.\n"
        "- Expert and student files contain coded identifiers only.\n\n"
        "## Licenses\n\n"
        "Code is licensed under the MIT License in LICENSE-CODE.txt. Public data, prompt templates, settings, and documentation are licensed under Creative Commons Attribution 4.0 International as stated in LICENSE-DATA.md. Third-party source inventories are not relicensed by this package.\n\n"
        "## Environment and Order\n\n"
        "Create a Python 3.12 environment and install requirements.txt. Run pytest tests -q before reproducing analyses. The main analysis scripts are in analysis, shared functions are in src, and fixed settings are in config/revision_config.json. DATA_DICTIONARY.md documents every released CSV and JSON artifact. No API credential is needed to regenerate the released statistical tables from the retained rankings and final qrels. No credential belongs in a file.\n\n"
        "This directory is a pre-release staging package. The final submission should cite an immutable tagged release at an exact commit.\n",
        encoding="utf-8",
    )


def artifact_description(path: Path) -> str:
    name = path.name
    exact = {
        "expert_anonymized_mapped.csv": "Long-form de-identified historical expert list ratings.",
        "expert_query_catalog.csv": "Expert query identifiers and query text used to decode the retained evaluation blocks.",
        "student_anonymized_complete_180.csv": "Long-form de-identified ratings for the 180 complete student responses.",
        "student_anonymized_complete_179_sensitivity.csv": "Student sensitivity dataset with the one unresolved exact duplicate removed.",
        "final_relevance_qrels.csv": "Final adjudicated 0-2 candidate-level relevance judgments for the frozen retrieval pool.",
        "historical_queries_from_logs.csv": "Historical computational queries parsed from the retained query logs.",
        "query_scenarios_original_and_expanded.csv": "Original and expanded computational query scenarios used in retrieval.",
        "query_scenarios_retrieval_annotation.csv": "Ten query scenarios used for the post-review candidate-level retrieval exercise.",
        "generation_filter_raw_responses.csv": "Preserved 200 generation-baseline prompts, raw responses, and parsed names.",
        "generation_filter_full_inventory_runs.csv": "Per-call generation counts and inventory matches for both fixed inventories.",
        "generation_filter_hit_evidence.csv": "Candidate-level generation hits with query and run provenance.",
        "retrieval_metrics_by_query.csv": "Candidate-level retrieval metrics by query, condition, and depth.",
        "retrieval_metrics_summary.csv": "Query-bootstrap retrieval metric summaries by condition.",
        "retrieval_metrics_baseline_pairwise.csv": "Paired retrieval-condition comparisons with exact sign-flip and Holm p-values.",
        "objective_diversity_existing_lists.csv": "Per-query objective intra-list diversity for all eight historical methods.",
        "objective_diversity_existing_summary.csv": "Method-level objective-diversity means, SDs, and query-bootstrap intervals.",
        "generation_baseline_cost_and_probability.csv": "Wilson intervals, expected candidates, costs, and cost multiples for ten hits.",
    }
    if name in exact:
        return exact[name]
    if name.startswith("expert_"):
        return "Derived historical expert-evaluation analysis artifact."
    if name.startswith("student_"):
        return "Derived student-evaluation analysis artifact."
    if name.startswith("retrieval_"):
        return "Derived first-stage retrieval, ablation, or sensitivity artifact."
    if name.startswith("generation_"):
        return "Derived generation-baseline accounting artifact."
    if name.startswith("dataset_"):
        return "Derived inventory-characterization artifact."
    if "annotation" in name or "adjudication" in name or "assessor" in name:
        return "Blinded annotation, agreement, or adjudication artifact."
    if "historical" in name:
        return "Historical-query or recommendation-list extraction artifact."
    return "Released reproduction artifact."


def write_data_dictionary() -> None:
    lines = [
        "# Data Dictionary",
        "",
        "This dictionary describes every released CSV and JSON data/result artifact. Row counts exclude each CSV header. Files in `data/` are de-identified inputs or retained evidence; files in `results/` are derived outputs. Private source inventories and questionnaire scans are not included.",
        "",
        "## Common Fields and Conventions",
        "",
        "- `evaluator_id` and `respondent_id`: de-identified codes; they are not names, emails, or participant identifiers outside this package.",
        "- `query_id`: scenario code such as `Q1`; expert history includes Q1-Q11, while computational retrieval uses ten scenarios.",
        "- `method` or `condition`: evaluated reranker or first-stage retrieval configuration.",
        "- `score`: historical list-level rating; its scale is defined by the file and accompanying analysis.",
        "- `relevance`: candidate judgment where 0 = not relevant, 1 = plausible, and 2 = strongly relevant.",
        "- `nDCG@10`: normalized discounted cumulative gain at rank 10.",
        "- `precision@10` or `P@10`: proportion of top-10 candidates judged relevant (relevance >= 1).",
        "- `pooled MAP@100`: average precision at 100 relative to judged-relevant candidates in the frozen pool.",
        "- `pooled relative recall`: judged-relevant candidates retrieved by a depth divided by all judged-relevant candidates for that query; it is not exhaustive inventory recall.",
        "- Confidence-interval columns ending in `_low` and `_high` contain the stated lower and upper 95% bounds.",
        "- `raw_p_value` is unadjusted; `holm_adjusted_p_value` applies Holm family-wise correction within the documented comparison family.",
        "",
        "## CSV Files",
        "",
    ]
    for path in sorted([*RELEASE.glob("data/*.csv"), *RELEASE.glob("results/*.csv")]):
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            rows = sum(1 for _ in reader)
        lines.extend(
            [
                f"### `{path.relative_to(RELEASE).as_posix()}`",
                "",
                artifact_description(path),
                "",
                f"Rows: {rows:,}",
                "",
                "Columns: " + ", ".join(f"`{column}`" for column in header),
                "",
            ]
        )
    lines.extend(["## JSON Files", ""])
    for path in sorted([*RELEASE.glob("data/*.json"), *RELEASE.glob("results/*.json")]):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            shape = "Top-level keys: " + ", ".join(f"`{key}`" for key in payload)
        elif isinstance(payload, list):
            shape = f"Top-level array items: {len(payload):,}"
        else:
            shape = f"Top-level JSON type: {type(payload).__name__}"
        lines.extend(
            [
                f"### `{path.relative_to(RELEASE).as_posix()}`",
                "",
                artifact_description(path),
                "",
                shape,
                "",
            ]
        )
    (RELEASE / "DATA_DICTIONARY.md").write_text(
        "\n".join(lines).rstrip() + "\n", encoding="utf-8"
    )


def scan_release() -> None:
    credential_pattern = re.compile(r"(?:sk|LA)-(?:proj-)?[A-Za-z0-9_-]{12,}")
    forbidden_names = {
        "historical_pipeline_sanitized",
        "domains_clean.csv",
        "annotation_candidate_key_private.csv",
    }
    credential_hits: list[str] = []
    forbidden_hits: list[str] = []
    for path in RELEASE.rglob("*"):
        if path.name in forbidden_names:
            forbidden_hits.append(str(path.relative_to(RELEASE)))
        if path.is_file() and path.suffix.lower() in {
            ".py", ".md", ".txt", ".json", ".csv", ".yml", ".yaml"
        }:
            text = path.read_text(encoding="utf-8", errors="replace")
            if credential_pattern.search(text):
                credential_hits.append(str(path.relative_to(RELEASE)))
    if forbidden_hits:
        raise RuntimeError(f"Private artifacts found in release: {forbidden_hits}")
    if credential_hits:
        raise RuntimeError(f"Credential-like strings found in release: {credential_hits}")


def write_public_manifest() -> None:
    rows = []
    for path in sorted(RELEASE.rglob("*")):
        if path.is_file() and path.name != "public_release_manifest.csv":
            rows.append(
                {
                    "path": path.relative_to(RELEASE).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    with (RELEASE / "public_release_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--confirm-sample-redistribution-rights",
        action="store_true",
        help="Include the 30,000-name sample and generated descriptions only after rights are confirmed.",
    )
    args = parser.parse_args()

    permissions = json.loads(
        (REVISION / "config" / "release_permissions.json").read_text(encoding="utf-8")
    )
    if permissions["artifacts"]["original_development_scripts"] != "private/hash only":
        raise RuntimeError("Release permission configuration is inconsistent")

    safe_recreate_release()
    (RELEASE / ".release-package").write_text(
        "Domain name recommender public reproduction package marker.\n", encoding="utf-8"
    )

    for filename in PUBLIC_ANALYSIS_FILES:
        copy_file(
            REVISION / "analysis" / filename,
            RELEASE / "analysis" / filename,
        )
    copy_file(REVISION / "src" / "domain_name_recommender" / "core.py", RELEASE / "src" / "domain_name_recommender" / "core.py")
    copy_file(REVISION / "src" / "domain_name_recommender" / "__init__.py", RELEASE / "src" / "domain_name_recommender" / "__init__.py")
    copy_file(REVISION / "tests" / "test_core.py", RELEASE / "tests" / "test_core.py")
    copy_file(REVISION / "requirements-revision.txt", RELEASE / "requirements.txt")
    copy_file(REVISION / ".env.example", RELEASE / ".env.example")
    copy_file(REVISION / "config" / "revision_config.json", RELEASE / "config" / "revision_config.json")
    copy_file(REVISION / "config" / "release_permissions.json", RELEASE / "config" / "release_permissions.json")
    copy_file(REVISION / "release_materials" / "PROMPTS_AND_SETTINGS.md", RELEASE / "PROMPTS_AND_SETTINGS.md")
    copy_file(REVISION / "release_materials" / "REPRODUCE.md", RELEASE / "REPRODUCE.md")

    for filename in PUBLIC_DATA_FILES:
        copy_file(REVISION / "data" / filename, RELEASE / "data" / filename)
    for filename in [
        "generation_filter_raw_responses.csv",
        "generation_filter_full_inventory_runs.csv",
        "generation_filter_hit_evidence.csv",
    ]:
        copy_file(
            ROOT / "generation_filter_experiment" / filename,
            RELEASE / "data" / filename,
        )
    for filename in PUBLIC_RESULT_FILES:
        copy_file(REVISION / "results" / filename, RELEASE / "results" / filename, required=False)

    qrels_released = (RELEASE / "data" / "final_relevance_qrels.csv").exists()

    private_hashes = [
        private_record(path, "Original development code is not part of the public curated reproduction package.")
        for path in PRIVATE_SOURCE_FILES
    ]
    full_inventory = ROOT / "historical_source" / "domains_clean.csv"
    private_hashes.append(
        private_record(full_inventory, "Marketplace-scale inventory is not redistributable through this package.")
    )

    sample = ROOT / "historical_source" / "domains_sample.csv"
    description_summary = None
    if args.confirm_sample_redistribution_rights:
        copy_file(sample, RELEASE / "data" / "domains_sample_30000.csv")
        description_summary = write_description_corpus(
            sample, RELEASE / "data" / "generated_domain_name_descriptions_30000.csv"
        )
    else:
        private_hashes.append(
            private_record(sample, "Redistribution rights have not yet been confirmed.")
        )

    (RELEASE / "private_artifact_hashes.json").write_text(
        json.dumps(private_hashes, indent=2), encoding="utf-8"
    )
    if description_summary is not None:
        (RELEASE / "data" / "generated_description_corpus_summary.json").write_text(
            json.dumps(description_summary, indent=2), encoding="utf-8"
        )

    (RELEASE / "LICENSE-CODE.txt").write_text(MIT_LICENSE, encoding="utf-8")
    (RELEASE / "LICENSE-DATA.md").write_text(
        "# Data and Documentation License\n\n"
        "Unless a file states otherwise, the public data, prompt templates, model settings, and documentation in this package are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/\n\n"
        "The license does not apply to source inventories withheld from this package, third-party trademarks, or material for which the authors do not hold redistribution rights.\n",
        encoding="utf-8",
    )
    (RELEASE / "SECURITY.md").write_text(
        "# Credential Handling\n\n"
        "No API credential is stored in this package. If a proprietary-model step is independently rerun, provide its credential through the process environment and do not commit credentials, .env files, or shell transcripts containing credentials.\n",
        encoding="utf-8",
    )
    write_readme(args.confirm_sample_redistribution_rights, qrels_released)
    write_data_dictionary()
    scan_release()
    write_public_manifest()
    print(f"Built permission-scoped release staging package at {RELEASE}")


if __name__ == "__main__":
    main()
