from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
RESULTS = REVISION / "results"
DATA = REVISION / "data"
SEED_A = 20260806
SEED_B = 20260807
POOL_DEPTH = 20


def candidate_id(query_id: str, domain_name: str) -> str:
    digest = hashlib.sha256(f"{query_id}|{domain_name}".encode("utf-8")).hexdigest()[:12]
    return f"C-{digest.upper()}"


def query_number(query_id: str) -> int:
    return int(query_id.removeprefix("Q"))


def read_rankings() -> pd.DataFrame:
    complete_path = (
        RESULTS / "retrieval_annotation_openai_complete_top100.csv"
        if (RESULTS / "retrieval_annotation_openai_complete_top100.csv").exists()
        else RESULTS / "historical_complete_cosine_top100.csv"
    )
    bm25_path = (
        RESULTS / "retrieval_annotation_bm25_rankings_top200.csv"
        if (RESULTS / "retrieval_annotation_bm25_rankings_top200.csv").exists()
        else RESULTS / "retrieval_bm25_rankings_top200.csv"
    )
    bge_path = (
        RESULTS / "retrieval_annotation_bge_rankings_top200.csv"
        if (RESULTS / "retrieval_annotation_bge_rankings_top200.csv").exists()
        else RESULTS / "retrieval_bge_open_source_rankings_top200.csv"
    )
    sources = [
        (complete_path, True),
        (bm25_path, True),
        (bge_path, True),
        (RESULTS / "retrieval_openai_ablation_rankings_top200.csv", False),
    ]
    frames: list[pd.DataFrame] = []
    for path, required in sources:
        if not path.exists():
            if required:
                raise FileNotFoundError(path)
            continue
        frame = pd.read_csv(path)
        frame["source_file"] = path.name
        frames.append(frame[["query_id", "condition", "rank", "domain_name", "source_file"]])
    rankings = pd.concat(frames, ignore_index=True)
    sensitivity_rows: list[dict] = []
    bge_sensitivity_path = (
        RESULTS / "retrieval_annotation_bge_depth_lambda_sensitivity.csv"
        if (RESULTS / "retrieval_annotation_bge_depth_lambda_sensitivity.csv").exists()
        else RESULTS / "retrieval_bge_depth_lambda_sensitivity.csv"
    )
    for sensitivity_path, prefix, required in [
        (bge_sensitivity_path, "BGE", True),
        (RESULTS / "retrieval_openai_depth_lambda_sensitivity.csv", "OpenAI", False),
    ]:
        if not sensitivity_path.exists():
            if required:
                raise FileNotFoundError(sensitivity_path)
            continue
        sensitivity = pd.read_csv(sensitivity_path)
        for row in sensitivity.itertuples(index=False):
            if row.method == "direct cosine":
                condition = f"{prefix} direct cosine k={int(row.candidate_depth)}"
            else:
                lambda_value = float(row._3)
                condition = (
                    f"{prefix} MMR k={int(row.candidate_depth)} "
                    f"lambda={lambda_value:.1f}"
                )
            for rank, domain_name in enumerate(str(row.top_10).split("; "), start=1):
                sensitivity_rows.append(
                    {
                        "query_id": row.query_id,
                        "condition": condition,
                        "rank": rank,
                        "domain_name": domain_name,
                        "source_file": sensitivity_path.name,
                    }
                )
    rankings = pd.concat([rankings, pd.DataFrame(sensitivity_rows)], ignore_index=True)
    rankings["domain_name"] = rankings["domain_name"].astype(str).str.strip().str.casefold()
    rankings = rankings.loc[rankings["rank"].between(1, 200)].copy()
    return rankings


def randomized_rows(public: pd.DataFrame, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    blocks: list[pd.DataFrame] = []
    ordered = public.assign(query_number=public["query_id"].map(query_number)).sort_values(
        ["query_number", "candidate_id"]
    )
    for query_id, group in ordered.groupby("query_id", sort=False):
        shuffled = group.iloc[rng.permutation(len(group))].copy()
        shuffled["display_order_within_query"] = np.arange(1, len(shuffled) + 1)
        blocks.append(shuffled.drop(columns="query_number"))
    return pd.concat(blocks, ignore_index=True).to_dict(orient="records")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rankings = read_rankings()
    query_path = (
        DATA / "query_scenarios_retrieval_annotation.csv"
        if (DATA / "query_scenarios_retrieval_annotation.csv").exists()
        else DATA / "query_scenarios_original_and_expanded.csv"
    )
    queries = pd.read_csv(query_path)[[
        "query_id",
        "original_query",
    ]]

    source_rows: list[dict] = []
    public_rows: list[dict] = []
    for (query_id, domain_name), group in rankings.groupby(
        ["query_id", "domain_name"], sort=True
    ):
        cid = candidate_id(query_id, domain_name)
        if int(group["rank"].min()) <= POOL_DEPTH:
            public_rows.append(
                {
                    "candidate_id": cid,
                    "query_id": query_id,
                    "domain_name": domain_name,
                }
            )
        for row in group.itertuples(index=False):
            source_rows.append(
                {
                    "candidate_id": cid,
                    "query_id": query_id,
                    "domain_name": domain_name,
                    "condition": row.condition,
                    "rank": int(row.rank),
                    "source_file": row.source_file,
                }
            )

    public = pd.DataFrame(public_rows).merge(queries, on="query_id", validate="many_to_one")
    public = public[["candidate_id", "query_id", "original_query", "domain_name"]]
    private_key = pd.DataFrame(source_rows).sort_values(
        ["query_id", "candidate_id", "condition", "rank"]
    )
    public.to_csv(DATA / "annotation_candidates_public.csv", index=False)
    private_key.to_csv(DATA / "annotation_candidate_key_private.csv", index=False)

    industry_expert = randomized_rows(public, SEED_A)
    author = randomized_rows(public, SEED_B)
    (DATA / "annotation_industry_expert_rows.json").write_text(
        json.dumps(industry_expert, ensure_ascii=False), encoding="utf-8"
    )
    (DATA / "annotation_author_rows.json").write_text(
        json.dumps(author, ensure_ascii=False), encoding="utf-8"
    )
    adjudication = (
        public.assign(query_number=public["query_id"].map(query_number))
        .sort_values(["query_number", "candidate_id"])
        .drop(columns="query_number")
        .to_dict(orient="records")
    )
    (DATA / "annotation_adjudication_rows.json").write_text(
        json.dumps(adjudication, ensure_ascii=False), encoding="utf-8"
    )

    counts = public.groupby("query_id").size().rename("unique_candidates").reset_index()
    counts["query_number"] = counts["query_id"].map(query_number)
    counts = counts.sort_values("query_number").drop(columns="query_number")
    counts.to_csv(RESULTS / "annotation_pool_counts_by_query.csv", index=False)
    summary = {
        "pooling_rule": (
            f"TREC-style depth-{POOL_DEPTH} union per query across historical OpenAI complete "
            "cosine retrieval and every BM25 and BGE retrieval/ablation condition; exact "
            "query-name pairs deduplicated, plus the approved OpenAI embedding conditions when "
            "their result file is present, and every top-10 candidate from each available depth "
            "and MMR-lambda sensitivity sweep. Full baseline source ranks through 200 and all "
            "sensitivity top-10 memberships remain in the private key."
        ),
        "pool_depth_per_condition": POOL_DEPTH,
        "total_unique_query_candidate_pairs": int(len(public)),
        "counts_by_query": dict(zip(counts["query_id"], counts["unique_candidates"], strict=True)),
        "author_a_seed": SEED_A,
        "author_b_seed": SEED_B,
        "relevance_scale": {
            "0": "not relevant",
            "1": "plausible",
            "2": "strongly relevant",
        },
        "method_and_rank_blinded": True,
        "all_source_memberships_retained_in_private_key": True,
        "all_depth_lambda_sensitivity_top_10_candidates_judged": True,
        "openai_embedding_conditions_included": (
            RESULTS / "retrieval_openai_ablation_rankings_top200.csv"
        ).exists(),
        "annotation_query_replacement_included": (
            RESULTS / "annotation_query_replacement_manifest.json"
        ).exists(),
    }
    (RESULTS / "annotation_pool_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(public):,} unique blinded query-candidate pairs")


if __name__ == "__main__":
    main()
