from __future__ import annotations

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data"
RESULTS = PACKAGE / "results"
OUTPUT = PACKAGE / "reproduced"

PRIMARY_CONDITIONS = [
    "OpenAI complete cosine retrieval",
    "BM25 expanded descriptions + original query",
    "BM25 raw domain names + original query",
    "BGE raw domain names + original query",
    "BGE raw domain names + expanded query",
    "BGE expanded descriptions + original query",
    "BGE expanded descriptions + expanded query",
]
METRIC_SPECS = [
    ("ndcg", 10, "nDCG@10"),
    ("pooled_precision_lower_bound", 10, "precision@10"),
    ("pooled_precision_lower_bound", 100, "pooled precision lower bound@100"),
    ("pooled_average_precision", 100, "pooled MAP@100"),
    ("pooled_relative_recall", 50, "pooled relative recall@50"),
    ("pooled_relative_recall", 100, "pooled relative recall@100"),
    ("pooled_relative_recall", 200, "pooled relative recall@200"),
]


def load_rankings() -> pd.DataFrame:
    frames = []
    for name in [
        "retrieval_annotation_openai_complete_top100.csv",
        "retrieval_annotation_bge_rankings_top200.csv",
        "retrieval_annotation_bm25_rankings_top200.csv",
    ]:
        frame = pd.read_csv(RESULTS / name)
        frames.append(frame[["query_id", "condition", "rank", "domain_name"]])

    sensitivity = pd.read_csv(
        RESULTS / "retrieval_annotation_bge_depth_lambda_sensitivity.csv"
    )
    sensitivity_rows: list[dict] = []
    for item in sensitivity.itertuples(index=False):
        depth = int(item.candidate_depth)
        if item.method == "direct cosine":
            condition = f"BGE direct cosine k={depth}"
        else:
            condition = f"BGE MMR k={depth} lambda={float(item._3):.1f}"
        names = [name.strip() for name in str(item.top_10).split(";") if name.strip()]
        if len(names) != 10:
            raise ValueError(
                f"{item.query_id} {condition} contains {len(names)} names, expected 10"
            )
        sensitivity_rows.extend(
            {
                "query_id": item.query_id,
                "condition": condition,
                "rank": rank,
                "domain_name": name,
            }
            for rank, name in enumerate(names, start=1)
        )
    frames.append(pd.DataFrame(sensitivity_rows))

    rankings = pd.concat(frames, ignore_index=True)
    rankings["rank"] = pd.to_numeric(rankings["rank"], errors="raise").astype(int)
    rankings["domain_name"] = rankings["domain_name"].astype(str).str.strip().str.lower()
    duplicate_rank = rankings.duplicated(["query_id", "condition", "rank"])
    if duplicate_rank.any():
        raise ValueError("Released ranking files contain duplicate query/condition/rank rows")
    return rankings


def ndcg_at_k(relevances: np.ndarray, k: int, ideal: np.ndarray) -> float:
    rel = relevances[:k]
    discounts = 1.0 / np.log2(np.arange(2, len(rel) + 2))
    dcg = float(np.sum((np.power(2.0, rel) - 1.0) * discounts))
    ideal_rel = np.sort(ideal)[::-1][:k]
    ideal_discounts = 1.0 / np.log2(np.arange(2, len(ideal_rel) + 2))
    idcg = float(np.sum((np.power(2.0, ideal_rel) - 1.0) * ideal_discounts))
    return dcg / idcg if idcg else 0.0


def average_precision_at_k(binary_relevance: np.ndarray, total_relevant: int, k: int) -> float:
    rel = binary_relevance[:k]
    hits = np.cumsum(rel)
    precisions = hits / np.arange(1, len(rel) + 1)
    denominator = min(total_relevant, k)
    return float(np.sum(precisions * rel) / denominator) if denominator else 0.0


def score_rankings(rankings: pd.DataFrame, qrels: pd.DataFrame) -> pd.DataFrame:
    judged = rankings.merge(
        qrels,
        on=["query_id", "domain_name"],
        how="inner",
        validate="many_to_one",
    )
    rows: list[dict] = []
    for query_id, query_qrels in qrels.groupby("query_id"):
        ideal = query_qrels["relevance"].to_numpy(dtype=float)
        total_relevant = int((query_qrels["relevance"] >= 1).sum())
        query_rankings = rankings.loc[rankings["query_id"].eq(query_id)]
        for condition, all_group in query_rankings.groupby("condition"):
            group = judged.loc[
                judged["query_id"].eq(query_id) & judged["condition"].eq(condition)
            ].sort_values("rank").drop_duplicates("domain_name")
            maximum_rank = int(all_group["rank"].max())
            rank_relevance = np.zeros(maximum_rank, dtype=float)
            rank_judged = np.zeros(maximum_rank, dtype=bool)
            for item in group.itertuples(index=False):
                rank_relevance[int(item.rank) - 1] = float(item.relevance)
                rank_judged[int(item.rank) - 1] = True
            binary = (rank_relevance >= 1).astype(int)
            for depth in [10, 50, 100, 200]:
                available = min(depth, maximum_rank)
                judged_at_depth = int(rank_judged[:available].sum())
                relevant_at_depth = int(binary[:available].sum())
                rows.append(
                    {
                        "query_id": query_id,
                        "condition": condition,
                        "depth": depth,
                        "retrieved_at_depth": available,
                        "judged_at_depth": judged_at_depth,
                        "judged_fraction_at_depth": judged_at_depth / available if available else np.nan,
                        "ndcg": ndcg_at_k(rank_relevance, depth, ideal),
                        "pooled_precision_lower_bound": relevant_at_depth / available if available else np.nan,
                        "precision_among_judged": relevant_at_depth / judged_at_depth if judged_at_depth else np.nan,
                        "pooled_average_precision": average_precision_at_k(binary, total_relevant, depth),
                        "pooled_relative_recall": relevant_at_depth / total_relevant if total_relevant else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def paired_bootstrap_summary(metrics: pd.DataFrame, draws: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(20260806)
    rows: list[dict] = []
    query_count = metrics["query_id"].nunique()
    for source_column, depth, label in METRIC_SPECS:
        selected = metrics.loc[
            metrics["depth"].eq(depth) & metrics["retrieved_at_depth"].ge(depth)
        ]
        for condition, group in selected.groupby("condition"):
            if group["query_id"].nunique() != query_count:
                continue
            values = group.sort_values("query_id")[source_column].to_numpy(dtype=float)
            indices = rng.integers(0, len(values), size=(draws, len(values)))
            boot = values[indices].mean(axis=1)
            rows.append(
                {
                    "condition": condition,
                    "metric": label,
                    "queries": len(values),
                    "mean": float(values.mean()),
                    "bootstrap_95_ci_low": float(np.quantile(boot, 0.025)),
                    "bootstrap_95_ci_high": float(np.quantile(boot, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def exact_sign_flip_p_value(differences: np.ndarray) -> float:
    observed = abs(float(differences.mean()))
    signs = np.asarray(list(product([-1.0, 1.0], repeat=len(differences))))
    permuted = np.abs((signs * differences).mean(axis=1))
    return float(np.mean(permuted >= observed - 1e-12))


def paired_baseline_comparisons(metrics: pd.DataFrame, draws: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(20260806)
    rows: list[dict] = []
    available = set(metrics["condition"])
    conditions = [condition for condition in PRIMARY_CONDITIONS if condition in available]
    for source_column, depth, label in METRIC_SPECS:
        selected = metrics.loc[
            metrics["depth"].eq(depth)
            & metrics["retrieved_at_depth"].ge(depth)
            & metrics["condition"].isin(conditions)
        ]
        complete = [
            condition
            for condition in conditions
            if selected.loc[selected["condition"].eq(condition), "query_id"].nunique()
            == metrics["query_id"].nunique()
        ]
        pivot = selected.loc[selected["condition"].isin(complete)].pivot(
            index="query_id", columns="condition", values=source_column
        )
        for method_a, method_b in combinations(complete, 2):
            paired = pivot[[method_a, method_b]].dropna()
            differences = (paired[method_b] - paired[method_a]).to_numpy(dtype=float)
            indices = rng.integers(0, len(differences), size=(draws, len(differences)))
            bootstrap = differences[indices].mean(axis=1)
            sd = float(differences.std(ddof=1))
            rows.append(
                {
                    "metric": label,
                    "method_a": method_a,
                    "method_b": method_b,
                    "queries": len(differences),
                    "mean_difference_b_minus_a": float(differences.mean()),
                    "paired_effect_dz": float(differences.mean() / sd) if sd else 0.0,
                    "paired_bootstrap_95_ci_low": float(np.quantile(bootstrap, 0.025)),
                    "paired_bootstrap_95_ci_high": float(np.quantile(bootstrap, 0.975)),
                    "exact_sign_flip_raw_p_value": exact_sign_flip_p_value(differences),
                }
            )
    frame = pd.DataFrame(rows)
    adjusted = []
    for _, group in frame.groupby("metric", sort=False):
        block = group.copy()
        block["holm_adjusted_p_value"] = multipletests(
            block["exact_sign_flip_raw_p_value"], method="holm"
        )[1]
        adjusted.append(block)
    return pd.concat(adjusted, ignore_index=True)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    qrels = pd.read_csv(DATA / "final_relevance_qrels.csv")
    qrels["domain_name"] = qrels["domain_name"].astype(str).str.strip().str.lower()
    rankings = load_rankings()
    metrics = score_rankings(rankings, qrels)

    top_10 = metrics.loc[metrics["depth"].eq(10)]
    incomplete = top_10.loc[top_10["judged_fraction_at_depth"].lt(1.0)]
    if not incomplete.empty:
        raise ValueError(
            "Final qrels do not cover every released top-10 list:\n"
            + incomplete[["query_id", "condition", "judged_fraction_at_depth"]].to_string(index=False)
        )

    metrics.to_csv(OUTPUT / "retrieval_metrics_by_query.csv", index=False)
    paired_bootstrap_summary(metrics).to_csv(
        OUTPUT / "retrieval_metrics_summary.csv", index=False
    )
    paired_baseline_comparisons(metrics).to_csv(
        OUTPUT / "retrieval_metrics_baseline_pairwise.csv", index=False
    )
    print(f"Recomputed retrieval metrics from released rankings and qrels in {OUTPUT}")


if __name__ == "__main__":
    main()
