from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
RESULTS = REVISION / "results"
DATA = REVISION / "data"


def jaccard(first: set[str], second: set[str]) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 1.0


def top_names(frame: pd.DataFrame, count: int) -> set[str]:
    return set(frame.nsmallest(count, "rank")["domain_name"].astype(str))


def main() -> None:
    historical = pd.read_csv(RESULTS / "historical_complete_cosine_top100.csv")
    retrieval = pd.concat(
        [
            pd.read_csv(RESULTS / "retrieval_bm25_rankings_top200.csv"),
            pd.read_csv(RESULTS / "retrieval_bge_open_source_rankings_top200.csv"),
        ],
        ignore_index=True,
    )
    overlap_rows: list[dict] = []
    for query_id, historical_group in historical.groupby("query_id"):
        historical_top = top_names(historical_group, 10)
        for condition, group in retrieval.loc[retrieval["query_id"].eq(query_id)].groupby(
            "condition"
        ):
            condition_top = top_names(group, 10)
            overlap_rows.append(
                {
                    "query_id": query_id,
                    "condition": condition,
                    "top10_overlap_with_historical_openai_complete": len(
                        historical_top & condition_top
                    ),
                    "top10_jaccard_with_historical_openai_complete": jaccard(
                        historical_top, condition_top
                    ),
                }
            )
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(RESULTS / "retrieval_condition_top10_overlap.csv", index=False)
    overlap_summary = (
        overlap.groupby("condition")
        .agg(
            queries=("query_id", "nunique"),
            mean_top10_overlap=("top10_overlap_with_historical_openai_complete", "mean"),
            sd_top10_overlap=("top10_overlap_with_historical_openai_complete", "std"),
            mean_top10_jaccard=("top10_jaccard_with_historical_openai_complete", "mean"),
        )
        .reset_index()
    )
    overlap_summary.to_csv(RESULTS / "retrieval_condition_top10_overlap_summary.csv", index=False)

    sensitivity = pd.read_csv(RESULTS / "retrieval_bge_depth_lambda_sensitivity.csv")
    stability_rows: list[dict] = []
    grouping = ["query_id", "method", "lambda"]
    for keys, group in sensitivity.groupby(grouping, dropna=False):
        reference_row = group.loc[group["candidate_depth"].eq(100)]
        if reference_row.empty:
            continue
        reference = set(reference_row.iloc[0]["top_10"].split("; "))
        for row in group.itertuples(index=False):
            current = set(row.top_10.split("; "))
            stability_rows.append(
                {
                    "query_id": keys[0],
                    "method": keys[1],
                    "lambda": keys[2],
                    "candidate_depth": int(row.candidate_depth),
                    "reference_depth": 100,
                    "top10_overlap_with_depth_100": len(current & reference),
                    "top10_jaccard_with_depth_100": jaccard(current, reference),
                }
            )
    stability = pd.DataFrame(stability_rows)
    stability.to_csv(RESULTS / "retrieval_bge_depth_top10_stability.csv", index=False)
    stability_summary = (
        stability.groupby(["method", "lambda", "candidate_depth"], dropna=False)
        .agg(
            queries=("query_id", "nunique"),
            mean_top10_overlap=("top10_overlap_with_depth_100", "mean"),
            mean_top10_jaccard=("top10_jaccard_with_depth_100", "mean"),
        )
        .reset_index()
    )
    stability_summary.to_csv(
        RESULTS / "retrieval_bge_depth_top10_stability_summary.csv", index=False
    )

    bm25_metadata = json.loads((RESULTS / "retrieval_bm25_summary.json").read_text())
    bge_metadata = json.loads(
        (RESULTS / "retrieval_bge_open_source_metadata.json").read_text()
    )
    payload = {
        "overlap_reference": "historical OpenAI expanded-description/expanded-query cosine top 10",
        "conditions": int(retrieval["condition"].nunique()),
        "queries": int(retrieval["query_id"].nunique()),
        "bm25": bm25_metadata,
        "bge": bge_metadata,
        "artifact_sizes_bytes": {
            "historical_openai_faiss_index": (
                ROOT / "historical_source" / "vectorstore" / "faiss_index_l2.index"
            ).stat().st_size,
            "bge_expanded_description_vectors": (
                DATA / "bge_small_en_v1_5_domain_name_plus_description_vectors.npy"
            ).stat().st_size,
            "bge_raw_name_vectors": (
                DATA / "bge_small_en_v1_5_raw_domain_name_vectors.npy"
            ).stat().st_size,
        },
        "metric_interpretation": {
            "top10_overlap": "descriptive agreement with the historical complete retrieval, not relevance",
            "objective_diversity": "mean pairwise cosine distance, 1 - cosine similarity",
            "depth_stability": "set overlap/Jaccard of top-10 outputs against candidate depth 100",
        },
    }
    (RESULTS / "retrieval_no_input_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("Wrote retrieval overlap, stability, timing, and size summaries")


if __name__ == "__main__":
    main()
