from __future__ import annotations

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import krippendorff
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
RESULTS = REVISION / "results"
DATA = REVISION / "data"
PRIMARY_CONDITIONS = [
    "Historical OpenAI complete cosine retrieval",
    "OpenAI complete cosine retrieval",
    "BM25 expanded descriptions + original query",
    "BM25 raw domain names + original query",
    "BGE raw domain names + original query",
    "BGE raw domain names + expanded query",
    "BGE expanded descriptions + original query",
    "BGE expanded descriptions + expanded query",
]
OPTIONAL_OPENAI_CONDITIONS = [
    "raw dense: raw names + original query",
    "no domain-name expansion: raw names + expanded query",
    "no query expansion: expanded descriptions + original query",
    "complete: expanded descriptions + expanded query",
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


def read_ratings(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name="Ratings")
    expected = {"Candidate ID", "Query ID", "Domain name", "Relevance (0-2)"}
    if not expected.issubset(frame.columns):
        raise ValueError(f"{path.name} is missing required Ratings columns")
    frame = frame.rename(
        columns={
            "Candidate ID": "candidate_id",
            "Query ID": "query_id",
            "Domain name": "domain_name",
            "Relevance (0-2)": "relevance",
        }
    )
    if frame["relevance"].isna().any():
        raise ValueError(f"{path.name} contains blank relevance judgments")
    frame["relevance"] = pd.to_numeric(frame["relevance"], errors="raise").astype(int)
    if not frame["relevance"].isin([0, 1, 2]).all():
        raise ValueError(f"{path.name} contains a score outside 0, 1, 2")
    if frame["candidate_id"].duplicated().any():
        raise ValueError(f"{path.name} contains duplicate candidate IDs")
    return frame[["candidate_id", "query_id", "domain_name", "relevance"]]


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


def score_rankings(qrels: pd.DataFrame) -> pd.DataFrame:
    key = pd.read_csv(DATA / "annotation_candidate_key_private.csv")
    rankings = key.merge(qrels, on=["candidate_id", "query_id", "domain_name"], validate="many_to_one")
    rows: list[dict] = []
    for query_id, query_qrels in qrels.groupby("query_id"):
        ideal = query_qrels["relevance"].to_numpy(dtype=float)
        total_relevant = int((query_qrels["relevance"] >= 1).sum())
        for condition, group in rankings.loc[rankings["query_id"].eq(query_id)].groupby("condition"):
            ordered = group.sort_values("rank").drop_duplicates("candidate_id")
            maximum_rank = int(key.loc[
                key["query_id"].eq(query_id) & key["condition"].eq(condition), "rank"
            ].max())
            rank_relevance = np.zeros(maximum_rank, dtype=float)
            rank_judged = np.zeros(maximum_rank, dtype=bool)
            for item in ordered.itertuples(index=False):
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
                        "precision_among_judged": (
                            relevant_at_depth / judged_at_depth if judged_at_depth else np.nan
                        ),
                        "pooled_average_precision": average_precision_at_k(
                            binary, total_relevant, depth
                        ),
                        "pooled_relative_recall": (
                            float(relevant_at_depth / total_relevant)
                            if total_relevant
                            else 0.0
                        ),
                    }
                )
    return pd.DataFrame(rows)


def paired_bootstrap_summary(metrics: pd.DataFrame, draws: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(20260806)
    rows: list[dict] = []
    query_count = metrics["query_id"].nunique()
    for source_column, depth, label in METRIC_SPECS:
        selected = metrics.loc[
            metrics["depth"].eq(depth)
            & metrics["retrieved_at_depth"].ge(depth)
        ].copy()
        for condition, group in selected.groupby("condition"):
            if group["query_id"].nunique() != query_count:
                continue
            values = group.sort_values("query_id")[source_column].to_numpy(dtype=float)
            boot = np.mean(values[rng.integers(0, len(values), size=(draws, len(values)))], axis=1)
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


def paired_baseline_comparisons(
    metrics: pd.DataFrame, draws: int = 10_000
) -> pd.DataFrame:
    rng = np.random.default_rng(20260806)
    rows: list[dict] = []
    available_conditions = set(metrics["condition"])
    primary_conditions = [
        condition
        for condition in [*PRIMARY_CONDITIONS, *OPTIONAL_OPENAI_CONDITIONS]
        if condition in available_conditions
    ]
    for source_column, depth, label in METRIC_SPECS:
        selected = metrics.loc[
            metrics["depth"].eq(depth)
            & metrics["retrieved_at_depth"].ge(depth)
            & metrics["condition"].isin(primary_conditions)
        ]
        complete_conditions = [
            condition
            for condition in primary_conditions
            if selected.loc[selected["condition"].eq(condition), "query_id"].nunique()
            == metrics["query_id"].nunique()
        ]
        pivot = selected.loc[selected["condition"].isin(complete_conditions)].pivot(
            index="query_id", columns="condition", values=source_column
        )
        for method_a, method_b in combinations(complete_conditions, 2):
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
    adjusted_blocks: list[pd.DataFrame] = []
    for _, group in frame.groupby("metric", sort=False):
        block = group.copy()
        block["holm_adjusted_p_value"] = multipletests(
            block["exact_sign_flip_raw_p_value"], method="holm"
        )[1]
        adjusted_blocks.append(block)
    return pd.concat(adjusted_blocks, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--industry-expert", type=Path, required=True)
    parser.add_argument("--author", type=Path, required=True)
    parser.add_argument("--adjudicated", type=Path)
    args = parser.parse_args()

    industry_expert = read_ratings(args.industry_expert)
    author = read_ratings(args.author)
    merged = industry_expert.merge(
        author,
        on=["candidate_id", "query_id", "domain_name"],
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    alpha = float(
        krippendorff.alpha(
            reliability_data=np.vstack([merged["relevance_a"], merged["relevance_b"]]),
            level_of_measurement="ordinal",
        )
    )
    disagreements = merged.loc[merged["relevance_a"].ne(merged["relevance_b"])].copy()
    disagreements.to_csv(RESULTS / "assessor_rating_disagreements.csv", index=False)
    public = pd.read_csv(DATA / "annotation_candidates_public.csv")[[
        "candidate_id",
        "original_query",
    ]]
    adjudication_rows = disagreements.merge(
        public,
        on="candidate_id",
        how="left",
        validate="one_to_one",
    ).rename(
        columns={
            "relevance_a": "industry_employee_score",
            "relevance_b": "author_score",
        }
    )
    if adjudication_rows["original_query"].isna().any():
        raise ValueError("A disagreement is missing its blinded query description")
    adjudication_rows[
        [
            "candidate_id",
            "query_id",
            "original_query",
            "domain_name",
            "industry_employee_score",
            "author_score",
        ]
    ].to_json(
        DATA / "annotation_adjudication_disagreements.json",
        orient="records",
        force_ascii=False,
        indent=2,
    )
    (RESULTS / "assessor_rating_agreement.json").write_text(
        json.dumps(
            {
                "items": len(merged),
                "disagreements": len(disagreements),
                "krippendorff_alpha_ordinal": alpha,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.adjudicated:
        final = read_ratings(args.adjudicated)
        metrics = score_rankings(final)
        top_10 = metrics.loc[metrics["depth"].eq(10)]
        if not np.allclose(top_10["judged_fraction_at_depth"], 1.0):
            incomplete = top_10.loc[top_10["judged_fraction_at_depth"].lt(1.0), [
                "query_id", "condition", "judged_fraction_at_depth"
            ]]
            raise ValueError(
                "The qrels do not cover every top-10 candidate:\n"
                + incomplete.to_string(index=False)
            )
        metrics.to_csv(RESULTS / "retrieval_metrics_by_query.csv", index=False)
        paired_bootstrap_summary(metrics).to_csv(
            RESULTS / "retrieval_metrics_summary.csv", index=False
        )
        paired_baseline_comparisons(metrics).to_csv(
            RESULTS / "retrieval_metrics_baseline_pairwise.csv", index=False
        )
    print("Validated assessor ratings and wrote agreement outputs")


if __name__ == "__main__":
    main()
