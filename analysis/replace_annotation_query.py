from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from openai import OpenAI


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
DATA = REVISION / "data"
RESULTS = REVISION / "results"
CACHE = REVISION / "cache" / "fastembed"
TARGET_QUERY_ID = "Q2"
SOURCE_EXPERT_QUERY_ID = "Q11"
EXPANSION_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-large"
BGE_MODEL = "BAAI/bge-small-en-v1.5"
GPT_4O_MINI_INPUT_PER_MILLION = 0.15
GPT_4O_MINI_OUTPUT_PER_MILLION = 0.60
EMBEDDING_INPUT_PER_MILLION = 0.13
sys.path.insert(0, str(REVISION / "src"))
sys.path.insert(0, str(REVISION / "analysis"))

from domain_name_recommender.core import mmr_indices, normalize_rows, top_k_indices  # noqa: E402
from open_source_embedding_baseline import objective_diversity  # noqa: E402
from openai_embedding_ablations import load_historical_vectors  # noqa: E402
from retrieval_baselines_local import (  # noqa: E402
    bm25_matrix,
    bm25_scores,
    load_expanded_documents,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replacement_query() -> str:
    catalog = pd.read_csv(DATA / "expert_query_catalog.csv")
    row = catalog.loc[catalog["query_id"].eq(SOURCE_EXPERT_QUERY_ID)]
    if len(row) != 1:
        raise RuntimeError(f"Expected exactly one {SOURCE_EXPERT_QUERY_ID} source query")
    return str(row.iloc[0]["business_or_website_description"]).strip()


def expansion_prompt(query: str) -> str:
    return (
        "Please expand the following query to approximately 150 words, "
        "preserving its original intent and adding relevant details, so we can use it "
        f"better in cosine similarity search:\n\n{query}"
    )


def read_api_key(api_key_file: Path | None) -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key and api_key_file is not None:
        if not api_key_file.exists():
            raise RuntimeError(f"API key file does not exist: {api_key_file}")
        key = api_key_file.read_text(encoding="utf-8-sig").strip()
    if not key or key == "PASTE_YOUR_OPENAI_API_KEY_HERE":
        raise RuntimeError(
            "No OpenAI API key was found. Set OPENAI_API_KEY or place only the key "
            "in the file supplied with --api-key-file."
        )
    if not key.startswith("sk-") or any(character.isspace() for character in key):
        raise RuntimeError(
            "The API key file must contain only one OpenAI API key and no other text."
        )
    return key


def prepare_paid_query_artifacts(
    run_paid: bool, api_key_file: Path | None
) -> tuple[str, str, np.ndarray, dict]:
    original = replacement_query()
    vector_path = DATA / "annotation_replacement_openai_query_vectors.npy"
    evidence_path = RESULTS / "annotation_query_replacement_openai_usage.json"
    if vector_path.exists() and evidence_path.exists():
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        if evidence["original_query"] != original:
            raise RuntimeError("Saved replacement-query evidence does not match expert Q11")
        return original, evidence["expanded_query"], np.load(vector_path), evidence

    if not run_paid:
        raise RuntimeError(
            "Paid replacement-query artifacts do not exist. Run with --run from the "
            "PowerShell session where OPENAI_API_KEY is set."
        )
    key = read_api_key(api_key_file)
    client = OpenAI(api_key=key, max_retries=5, timeout=120.0)
    prompt = expansion_prompt(original)
    expansion = client.chat.completions.create(
        model=EXPANSION_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=500,
        temperature=0.7,
    )
    expanded = str(expansion.choices[0].message.content).strip()
    embeddings = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[original, expanded],
    )
    ordered = sorted(embeddings.data, key=lambda item: item.index)
    vectors = normalize_rows(
        np.asarray([item.embedding for item in ordered], dtype=np.float32)
    )
    np.save(vector_path, vectors)

    expansion_input = int(expansion.usage.prompt_tokens)
    expansion_output = int(expansion.usage.completion_tokens)
    embedding_tokens = int(embeddings.usage.total_tokens)
    cost = (
        expansion_input / 1_000_000 * GPT_4O_MINI_INPUT_PER_MILLION
        + expansion_output / 1_000_000 * GPT_4O_MINI_OUTPUT_PER_MILLION
        + embedding_tokens / 1_000_000 * EMBEDDING_INPUT_PER_MILLION
    )
    evidence = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reason": (
            "The Chinese-diaspora retail scenario was replaced before completion of "
            "the new candidate-level relevance assessment because non-Chinese-speaking "
            "assessors required translation to judge many candidate names."
        ),
        "target_query_id": TARGET_QUERY_ID,
        "source_expert_query_id": SOURCE_EXPERT_QUERY_ID,
        "original_query": original,
        "expanded_query": expanded,
        "expansion_model": EXPANSION_MODEL,
        "expansion_temperature": 0.7,
        "expansion_max_tokens": 500,
        "embedding_model": EMBEDDING_MODEL,
        "expansion_prompt_tokens": expansion_input,
        "expansion_completion_tokens": expansion_output,
        "embedding_input_tokens": embedding_tokens,
        "actual_cost_usd": cost,
        "credentials_stored": False,
    }
    evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return original, expanded, vectors, evidence


def write_query_set(original: str, expanded: str) -> pd.DataFrame:
    source_path = DATA / "query_scenarios_original_and_expanded.csv"
    queries = pd.read_csv(source_path)
    target = queries["query_id"].eq(TARGET_QUERY_ID)
    if target.sum() != 1:
        raise RuntimeError(f"Expected one {TARGET_QUERY_ID} row")
    queries.loc[target, "original_query"] = original
    queries.loc[target, "expanded_query"] = expanded
    queries.loc[target, "log_file"] = "replacement_from_expert_query_Q11"
    queries.loc[target, "historical_cosine_top_10"] = ""
    queries["annotation_query_source"] = "historical computational scenario"
    queries.loc[target, "annotation_query_source"] = (
        "expert Q11 substituted before candidate-level relevance assessment"
    )
    output = DATA / "query_scenarios_retrieval_annotation.csv"
    queries.to_csv(output, index=False)
    return queries


def replace_query_rows(path: Path, replacement: pd.DataFrame, output_name: str) -> None:
    existing = pd.read_csv(path)
    combined = pd.concat(
        [existing.loc[~existing["query_id"].eq(TARGET_QUERY_ID)], replacement],
        ignore_index=True,
    )
    combined.to_csv(RESULTS / output_name, index=False)


def build_bm25_replacement(names: list[str], original: str) -> pd.DataFrame:
    expanded_documents, _ = load_expanded_documents(names)
    raw_documents = [value.replace(".", " ").replace("-", " ").replace("_", " ") for value in names]
    conditions = []
    for label, documents in [
        ("BM25 expanded descriptions + original query", expanded_documents),
        ("BM25 raw domain names + original query", raw_documents),
    ]:
        vectorizer, counts, lengths, idf = bm25_matrix(documents)
        scores = bm25_scores(original, vectorizer, counts, lengths, idf)
        ranked = top_k_indices(scores, 200)
        for rank, index in enumerate(ranked, start=1):
            conditions.append(
                {
                    "query_id": TARGET_QUERY_ID,
                    "condition": label,
                    "query_text": original,
                    "rank": rank,
                    "domain_name": names[int(index)],
                    "score": float(scores[int(index)]),
                }
            )
    return pd.DataFrame(conditions)


def build_bge_replacement(
    names: list[str], original: str, expanded: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = TextEmbedding(model_name=BGE_MODEL, cache_dir=str(CACHE), threads=8)
    original_vector = normalize_rows(
        np.vstack(list(model.query_embed([original]))).astype(np.float32)
    )[0]
    expanded_vector = normalize_rows(
        np.vstack(list(model.query_embed([expanded]))).astype(np.float32)
    )[0]
    document_vectors = normalize_rows(
        np.load(DATA / "bge_small_en_v1_5_domain_name_plus_description_vectors.npy")
    )
    raw_vectors = normalize_rows(
        np.load(DATA / "bge_small_en_v1_5_raw_domain_name_vectors.npy")
    )

    ranking_rows = []
    for condition, vectors, query_vector in [
        ("BGE raw domain names + original query", raw_vectors, original_vector),
        ("BGE raw domain names + expanded query", raw_vectors, expanded_vector),
        ("BGE expanded descriptions + original query", document_vectors, original_vector),
        ("BGE expanded descriptions + expanded query", document_vectors, expanded_vector),
    ]:
        scores = vectors @ query_vector
        for rank, index in enumerate(top_k_indices(scores, 200), start=1):
            ranking_rows.append(
                {
                    "query_id": TARGET_QUERY_ID,
                    "condition": condition,
                    "rank": rank,
                    "domain_name": names[int(index)],
                    "cosine_similarity": float(scores[int(index)]),
                }
            )

    scores = document_vectors @ expanded_vector
    ranked_200 = top_k_indices(scores, 200)
    sensitivity_rows = []
    for depth in [50, 100, 200]:
        candidates = ranked_200[:depth]
        direct = candidates[:10]
        sensitivity_rows.append(
            {
                "query_id": TARGET_QUERY_ID,
                "candidate_depth": depth,
                "method": "direct cosine",
                "lambda": np.nan,
                "top_10": "; ".join(names[int(index)] for index in direct),
                "mean_query_similarity": float(scores[direct].mean()),
                "objective_intra_list_diversity": objective_diversity(
                    document_vectors[direct]
                ),
            }
        )
        for lambda_value in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
            relative = mmr_indices(
                document_vectors[candidates], expanded_vector, lambda_value, 10
            )
            selected = candidates[np.asarray(relative)]
            sensitivity_rows.append(
                {
                    "query_id": TARGET_QUERY_ID,
                    "candidate_depth": depth,
                    "method": "MMR",
                    "lambda": lambda_value,
                    "top_10": "; ".join(names[int(index)] for index in selected),
                    "mean_query_similarity": float(scores[selected].mean()),
                    "objective_intra_list_diversity": objective_diversity(
                        document_vectors[selected]
                    ),
                }
            )
    return pd.DataFrame(ranking_rows), pd.DataFrame(sensitivity_rows)


def build_openai_complete_replacement(
    expanded_vector: np.ndarray,
) -> pd.DataFrame:
    names, vectors = load_historical_vectors()
    scores = vectors @ expanded_vector
    rows = []
    for rank, index in enumerate(top_k_indices(scores, 100), start=1):
        rows.append(
            {
                "query_id": TARGET_QUERY_ID,
                "condition": "OpenAI complete cosine retrieval",
                "rank": rank,
                "domain_name": names[int(index)],
                "source_file": "replacement_from_expert_query_Q11",
            }
        )
    return pd.DataFrame(rows)


def write_openai_complete_file(replacement: pd.DataFrame) -> None:
    historical = pd.read_csv(RESULTS / "historical_complete_cosine_top100.csv")
    historical = historical.loc[~historical["query_id"].eq(TARGET_QUERY_ID)].copy()
    historical["condition"] = "OpenAI complete cosine retrieval"
    historical = historical.rename(columns={"source_log": "source_file"})
    pd.concat([historical, replacement], ignore_index=True).to_csv(
        RESULTS / "retrieval_annotation_openai_complete_top100.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="store_true",
        help="Make the low-cost query-expansion and two-query-embedding API calls if needed.",
    )
    parser.add_argument(
        "--api-key-file",
        type=Path,
        help=(
            "Read the OpenAI API key from a private local text file when "
            "OPENAI_API_KEY is unavailable."
        ),
    )
    args = parser.parse_args()
    original, expanded, openai_vectors, evidence = prepare_paid_query_artifacts(
        args.run, args.api_key_file
    )
    queries = write_query_set(original, expanded)
    names = pd.read_csv(ROOT / "historical_source" / "domains_sample.csv")["domain"].astype(str).tolist()

    bm25 = build_bm25_replacement(names, original)
    replace_query_rows(
        RESULTS / "retrieval_bm25_rankings_top200.csv",
        bm25,
        "retrieval_annotation_bm25_rankings_top200.csv",
    )
    bge, sensitivity = build_bge_replacement(names, original, expanded)
    replace_query_rows(
        RESULTS / "retrieval_bge_open_source_rankings_top200.csv",
        bge,
        "retrieval_annotation_bge_rankings_top200.csv",
    )
    replace_query_rows(
        RESULTS / "retrieval_bge_depth_lambda_sensitivity.csv",
        sensitivity,
        "retrieval_annotation_bge_depth_lambda_sensitivity.csv",
    )
    openai_complete = build_openai_complete_replacement(openai_vectors[1])
    write_openai_complete_file(openai_complete)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_query_id": TARGET_QUERY_ID,
        "source_expert_query_id": SOURCE_EXPERT_QUERY_ID,
        "old_query_retained_in_historical_studies": True,
        "new_query": original,
        "new_query_set_sha256": sha256(DATA / "query_scenarios_retrieval_annotation.csv"),
        "openai_query_preparation_cost_usd": evidence["actual_cost_usd"],
        "query_count": int(len(queries)),
        "replacement_outputs": [
            "data/query_scenarios_retrieval_annotation.csv",
            "results/retrieval_annotation_openai_complete_top100.csv",
            "results/retrieval_annotation_bm25_rankings_top200.csv",
            "results/retrieval_annotation_bge_rankings_top200.csv",
            "results/retrieval_annotation_bge_depth_lambda_sensitivity.csv",
        ],
    }
    (RESULTS / "annotation_query_replacement_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        "Replaced annotation Q2 with expert Q11 mobile-repair scenario and rebuilt "
        "the local and OpenAI-complete retrieval candidates"
    )


if __name__ == "__main__":
    main()
