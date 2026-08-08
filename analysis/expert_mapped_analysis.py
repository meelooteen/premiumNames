from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path

import krippendorff
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RELEASE_MODE = (PACKAGE_ROOT / ".release-package").exists()
if RELEASE_MODE:
    ROOT = PACKAGE_ROOT
    SOURCE = None
    DATA = ROOT / "data"
    RESULTS = ROOT / "reproduced"
else:
    ROOT = Path(__file__).resolve().parents[2]
    SOURCE = ROOT / "historical_source" / "testData" / "results.xlsx"
    DATA = ROOT / "revision1" / "data"
    RESULTS = ROOT / "revision1" / "results"
SEED = 20260806
QUERY_IDS = [f"Q{number}" for number in range(1, 12)]
METHODS = [
    "Cosine",
    "MMR",
    "GPT-4o",
    "GPT-4o-mini",
    "GPT-4",
    "Llama 3.3 70B",
    "Llama 3.2 1B",
    "Llama 3.2 3B",
]
METRICS = ["ordinal", "relevance", "variety"]


def natural_query_key(query_id: str) -> int:
    return int(query_id.removeprefix("Q"))


def load_expert_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if RELEASE_MODE:
        long = pd.read_csv(DATA / "expert_anonymized_mapped.csv")
        required = {
            "evaluator_id",
            "evaluation_block",
            "query_id",
            "method_number",
            "method",
            "metric",
            "score",
        }
        if not required.issubset(long.columns):
            raise ValueError("Released expert data is missing required columns")
        if len(long) != 110 * 8 * 3:
            raise ValueError(f"Expected 2,640 released expert scores, found {len(long)}")
        long["method"] = pd.Categorical(long["method"], METHODS, ordered=True)
        long["query_id"] = pd.Categorical(long["query_id"], QUERY_IDS, ordered=True)
        raw = long[["evaluator_id", "evaluation_block", "query_id"]].drop_duplicates()
        if len(raw) != 110 or raw["evaluator_id"].nunique() != 22:
            raise ValueError("Released expert block structure is inconsistent")
        per_evaluator = raw.groupby("evaluator_id").size()
        repeated_assignments = (
            raw.groupby(["evaluator_id", "query_id"], observed=True)
            .size()
            .loc[lambda values: values > 1]
            .reset_index(name="blocks")
        )
        validation = {
            "source": "data/expert_anonymized_mapped.csv",
            "evaluation_blocks": int(len(raw)),
            "evaluators": int(raw["evaluator_id"].nunique()),
            "blocks_per_evaluator": {
                "minimum": int(per_evaluator.min()),
                "maximum": int(per_evaluator.max()),
                "distribution": {
                    str(int(blocks)): int(count)
                    for blocks, count in per_evaluator.value_counts().sort_index().items()
                },
            },
            "query_ids": QUERY_IDS,
            "query_block_counts": {
                str(query_id): int(count)
                for query_id, count in raw["query_id"].value_counts().sort_index().items()
            },
            "method_columns_decoded": True,
            "method_key": dict(enumerate(METHODS, start=1)),
            "list_randomization": "confirmed by author; released scores are decoded to method identity",
            "repeated_evaluator_query_assignments": repeated_assignments.to_dict(orient="records"),
            "interpretation_of_repeated_assignments": "Retained as observed allocation records and clustered by evaluator.",
            "personal_information_in_release_outputs": False,
            "release_mode": True,
        }
        return raw, long, validation

    raw = pd.read_excel(SOURCE, sheet_name="Sheet1")
    method_key = pd.read_excel(SOURCE, sheet_name="Sheet2", header=None)
    query_column = raw.columns[-1]
    raw = raw.rename(columns={query_column: "query_id"})

    expected_method_key = dict(enumerate(METHODS, start=1))
    observed_method_key = {
        int(row.iloc[0]): str(row.iloc[1]).replace("GPT4", "GPT-4", 1)
        for _, row in method_key.iterrows()
    }
    observed_method_key[4] = "GPT-4o-mini"
    if observed_method_key != expected_method_key:
        raise ValueError(f"Unexpected method key: {observed_method_key}")

    raw["evaluator_id"] = pd.factorize(raw["Evaluator name"], sort=False)[0] + 1
    raw["evaluator_id"] = raw["evaluator_id"].map(lambda value: f"E{value:02d}")
    raw["evaluation_block"] = np.arange(1, len(raw) + 1)
    raw["query_id"] = raw["query_id"].astype(str).str.strip().str.upper()

    if len(raw) != 110:
        raise ValueError(f"Expected 110 expert blocks, found {len(raw)}")
    if raw["evaluator_id"].nunique() != 22:
        raise ValueError("Expected 22 de-identified evaluators")
    if set(raw["query_id"]) != set(QUERY_IDS):
        raise ValueError(f"Unexpected query IDs: {sorted(set(raw['query_id']))}")

    long_rows: list[dict] = []
    for _, row in raw.iterrows():
        for method_number, method in enumerate(METHODS, start=1):
            for metric in METRICS:
                source_metric = metric.capitalize()
                long_rows.append(
                    {
                        "evaluator_id": row["evaluator_id"],
                        "evaluation_block": int(row["evaluation_block"]),
                        "query_id": row["query_id"],
                        "method_number": method_number,
                        "method": method,
                        "metric": metric,
                        "score": float(row[f"{source_metric} {method_number}"]),
                    }
                )
    long = pd.DataFrame(long_rows)
    long["method"] = pd.Categorical(long["method"], METHODS, ordered=True)
    long["query_id"] = pd.Categorical(long["query_id"], QUERY_IDS, ordered=True)

    score_columns = [
        f"{metric.capitalize()} {number}"
        for number in range(1, 9)
        for metric in METRICS
    ]
    exact_duplicate_rows = int(raw[score_columns + ["query_id"]].duplicated().sum())
    per_evaluator = raw.groupby("evaluator_id").size()
    repeated_assignments = (
        raw.groupby(["evaluator_id", "query_id"], observed=True)
        .size()
        .loc[lambda values: values > 1]
        .reset_index(name="blocks")
    )
    validation = {
        "source": str(SOURCE.relative_to(ROOT)),
        "evaluation_blocks": int(len(raw)),
        "evaluators": int(raw["evaluator_id"].nunique()),
        "blocks_per_evaluator": {
            "minimum": int(per_evaluator.min()),
            "maximum": int(per_evaluator.max()),
            "distribution": {
                str(int(blocks)): int(count)
                for blocks, count in per_evaluator.value_counts().sort_index().items()
            },
        },
        "query_ids": QUERY_IDS,
        "query_block_counts": {
            query_id: int(count)
            for query_id, count in raw["query_id"].value_counts().sort_index(key=lambda index: index.map(natural_query_key)).items()
        },
        "method_columns_decoded": True,
        "method_key": expected_method_key,
        "list_randomization": "confirmed by author; the workbook stores scores decoded to method identity",
        "exact_duplicate_score_and_query_rows": exact_duplicate_rows,
        "repeated_evaluator_query_assignments": repeated_assignments.to_dict(orient="records"),
        "interpretation_of_repeated_assignments": (
            "Retained as observed allocation records. Repeated observations are clustered by evaluator; "
            "no data-entry error is presumed."
        ),
        "personal_information_in_release_outputs": False,
    }
    return raw, long, validation


def cluster_bootstrap_method_ci(
    frame: pd.DataFrame, draws: int = 10_000
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(SEED)
    evaluators = frame["evaluator_id"].unique()
    estimates = {method: np.empty(draws) for method in METHODS}
    grouped = {evaluator: frame.loc[frame["evaluator_id"].eq(evaluator)] for evaluator in evaluators}
    for draw in range(draws):
        sampled = rng.choice(evaluators, size=len(evaluators), replace=True)
        sample = pd.concat([grouped[evaluator] for evaluator in sampled], ignore_index=True)
        means = sample.groupby("method", observed=True)["score"].mean()
        for method in METHODS:
            estimates[method][draw] = means.loc[method]
    return {
        method: tuple(float(value) for value in np.quantile(values, [0.025, 0.975]))
        for method, values in estimates.items()
    }


def adjusted_design_vectors(fit) -> dict[str, np.ndarray]:
    design_info = fit.model.data.design_info
    vectors: dict[str, np.ndarray] = {}
    for method in METHODS:
        grid = pd.DataFrame(
            {
                "method": pd.Categorical([method] * len(QUERY_IDS), METHODS, ordered=True),
                "query_id": pd.Categorical(QUERY_IDS, QUERY_IDS, ordered=True),
            }
        )
        matrix = np.asarray(patsy.build_design_matrices([design_info], grid)[0])
        vectors[method] = matrix.mean(axis=0)
    return vectors


def fit_gee_metric(frame: pd.DataFrame, metric: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    metric_frame = frame.loc[frame["metric"].eq(metric)].copy()
    model = smf.gee(
        "score ~ C(method) + C(query_id)",
        groups="evaluator_id",
        data=metric_frame,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    fit = model.fit(cov_type="bias_reduced", maxiter=500)
    covariance = np.asarray(fit.cov_params())
    vectors = adjusted_design_vectors(fit)
    cluster_df = metric_frame["evaluator_id"].nunique() - 1
    critical = stats.t.ppf(0.975, cluster_df)

    adjusted_rows: list[dict] = []
    for method in METHODS:
        vector = vectors[method]
        estimate = float(vector @ fit.params.to_numpy())
        se = float(math.sqrt(max(0.0, vector @ covariance @ vector)))
        adjusted_rows.append(
            {
                "metric": metric,
                "method": method,
                "adjusted_mean_equal_weight_across_queries": estimate,
                "cluster_robust_se": se,
                "cluster_t_95_ci_low": estimate - critical * se,
                "cluster_t_95_ci_high": estimate + critical * se,
                "clusters": int(metric_frame["evaluator_id"].nunique()),
                "observations": int(len(metric_frame.loc[metric_frame["method"].eq(method)])),
            }
        )

    pairwise_rows: list[dict] = []
    for first, second in combinations(METHODS, 2):
        contrast = vectors[second] - vectors[first]
        estimate = float(contrast @ fit.params.to_numpy())
        se = float(math.sqrt(max(0.0, contrast @ covariance @ contrast)))
        statistic = estimate / se if se else np.nan
        p_value = 2 * stats.t.sf(abs(statistic), cluster_df) if se else np.nan
        pairwise_rows.append(
            {
                "metric": metric,
                "method_a": first,
                "method_b": second,
                "adjusted_difference_b_minus_a": estimate,
                "cluster_robust_se": se,
                "cluster_t_statistic": statistic,
                "cluster_df": cluster_df,
                "raw_p_value": p_value,
                "cluster_t_95_ci_low": estimate - critical * se,
                "cluster_t_95_ci_high": estimate + critical * se,
            }
        )
    valid_p = [row["raw_p_value"] for row in pairwise_rows]
    adjusted_p = multipletests(valid_p, method="holm")[1]
    for row, value in zip(pairwise_rows, adjusted_p, strict=True):
        row["holm_adjusted_p_value"] = float(value)

    parameter_names = list(fit.params.index)
    method_positions = [index for index, name in enumerate(parameter_names) if name.startswith("C(method)")]
    query_positions = [index for index, name in enumerate(parameter_names) if name.startswith("C(query_id)")]

    def omnibus(positions: list[int]) -> dict:
        restriction = np.zeros((len(positions), len(parameter_names)))
        for row_index, parameter_index in enumerate(positions):
            restriction[row_index, parameter_index] = 1.0
        result = fit.wald_test(restriction, scalar=True)
        return {
            "chi_square": float(np.asarray(result.statistic).squeeze()),
            "df": len(positions),
            "p_value": float(np.asarray(result.pvalue).squeeze()),
        }

    summary = {
        "metric": metric,
        "scale": "1-8 rank, higher is preferred" if metric == "ordinal" else "1-10 list-level rating, higher is better",
        "model": "Gaussian marginal GEE on the observed score scale",
        "formula": "score ~ method + query_id",
        "cluster": "evaluator_id",
        "working_correlation": "exchangeable",
        "covariance": "bias-reduced cluster-robust",
        "clusters": int(metric_frame["evaluator_id"].nunique()),
        "observations": int(len(metric_frame)),
        "converged": bool(fit.converged),
        "method_omnibus": omnibus(method_positions),
        "query_omnibus": omnibus(query_positions),
        "interaction": (
            "Not fitted as a primary term: 88 method-query cells with only 9-12 blocks per query "
            "would be over-parameterized relative to 22 evaluator clusters. Query-specific raw results are reported separately."
        ),
        "ordinal_caution": (
            "For preference, GEE is used as a marginal rank-score model, not as an interval-scale claim. "
            "Tie-aware paired results and evaluator-clustered bootstrap intervals are reported as validation."
            if metric == "ordinal"
            else None
        ),
    }
    return summary, pd.DataFrame(adjusted_rows), pd.DataFrame(pairwise_rows)


def raw_descriptives(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    method_rows: list[dict] = []
    query_rows: list[dict] = []
    for metric in METRICS:
        metric_frame = long.loc[long["metric"].eq(metric)].copy()
        bootstrap = cluster_bootstrap_method_ci(metric_frame)
        for method in METHODS:
            group = metric_frame.loc[metric_frame["method"].eq(method), "score"]
            low, high = bootstrap[method]
            method_rows.append(
                {
                    "metric": metric,
                    "method": method,
                    "n_blocks": int(group.size),
                    "n_evaluators": int(metric_frame.loc[metric_frame["method"].eq(method), "evaluator_id"].nunique()),
                    "mean": float(group.mean()),
                    "sd": float(group.std(ddof=1)),
                    "median": float(group.median()),
                    "evaluator_cluster_bootstrap_95_ci_low": low,
                    "evaluator_cluster_bootstrap_95_ci_high": high,
                }
            )
        for (query_id, method), group in metric_frame.groupby(["query_id", "method"], observed=True):
            values = group["score"]
            sem = float(values.sem(ddof=1))
            critical = stats.t.ppf(0.975, max(1, len(values) - 1))
            query_rows.append(
                {
                    "metric": metric,
                    "query_id": str(query_id),
                    "method": str(method),
                    "n_blocks": int(len(values)),
                    "n_evaluators": int(group["evaluator_id"].nunique()),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "se": sem,
                    "t_95_ci_low": float(values.mean() - critical * sem),
                    "t_95_ci_high": float(values.mean() + critical * sem),
                }
            )
    return pd.DataFrame(method_rows), pd.DataFrame(query_rows)


def preference_tie_results(long: pd.DataFrame) -> pd.DataFrame:
    frame = long.loc[long["metric"].eq("ordinal")].pivot(
        index=["evaluator_id", "evaluation_block", "query_id"],
        columns="method",
        values="score",
    )
    rows: list[dict] = []
    for first, second in combinations(METHODS, 2):
        difference = (frame[second] - frame[first]).dropna()
        nonzero = difference.loc[~difference.eq(0)]
        if len(nonzero):
            wilcoxon = stats.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided", method="auto")
            ranks = stats.rankdata(np.abs(nonzero))
            signed_rank_biserial = float(
                (ranks[nonzero.to_numpy() > 0].sum() - ranks[nonzero.to_numpy() < 0].sum()) / ranks.sum()
            )
            p_value = float(wilcoxon.pvalue)
        else:
            signed_rank_biserial = 0.0
            p_value = 1.0
        rows.append(
            {
                "method_a": first,
                "method_b": second,
                "blocks": int(len(difference)),
                "wins_for_b": int((difference > 0).sum()),
                "ties": int((difference == 0).sum()),
                "wins_for_a": int((difference < 0).sum()),
                "median_difference_b_minus_a": float(difference.median()),
                "paired_rank_biserial_b_minus_a": signed_rank_biserial,
                "wilcoxon_raw_p_value": p_value,
                "caution": "Wilcoxon p-values are supplemental because blocks repeat within evaluator.",
            }
        )
    adjusted = multipletests([row["wilcoxon_raw_p_value"] for row in rows], method="holm")[1]
    for row, value in zip(rows, adjusted, strict=True):
        row["wilcoxon_holm_adjusted_p_value"] = float(value)
    return pd.DataFrame(rows)


def agreement_results(long: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for metric in METRICS:
        metric_frame = long.loc[long["metric"].eq(metric)].copy()
        for scope, scope_frame in [("overall", metric_frame), *[(query_id, metric_frame.loc[metric_frame["query_id"].eq(query_id)]) for query_id in QUERY_IDS]]:
            aggregated = (
                scope_frame.groupby(["evaluator_id", "query_id", "method"], observed=True, as_index=False)["score"]
                .mean()
            )
            aggregated["unit"] = aggregated["query_id"].astype(str) + "|" + aggregated["method"].astype(str)
            matrix = aggregated.pivot(index="evaluator_id", columns="unit", values="score")
            valid_columns = matrix.columns[matrix.notna().sum(axis=0) >= 2]
            matrix = matrix.loc[:, valid_columns]
            alpha = krippendorff.alpha(
                reliability_data=matrix.to_numpy(dtype=float),
                level_of_measurement="ordinal",
            )
            rows.append(
                {
                    "metric": metric,
                    "scope": scope,
                    "krippendorff_alpha_ordinal": float(alpha),
                    "evaluators_with_data": int(matrix.notna().any(axis=1).sum()),
                    "query_method_units": int(matrix.shape[1]),
                    "ratings_after_within_evaluator_duplicate_aggregation": int(matrix.notna().sum().sum()),
                    "duplicate_handling": "Repeated evaluator-query-method scores, where present, were averaged before agreement calculation.",
                }
            )
    return pd.DataFrame(rows)


def build_llama_focus(
    adjusted_frames: dict[str, pd.DataFrame],
    pairwise_frames: dict[str, pd.DataFrame],
) -> dict:
    target = "Llama 3.2 1B"
    metric_summary: dict[str, dict] = {}
    for metric in METRICS:
        adjusted = adjusted_frames[metric].sort_values(
            "adjusted_mean_equal_weight_across_queries", ascending=False
        ).reset_index(drop=True)
        target_row = adjusted.loc[adjusted["method"].eq(target)].iloc[0]
        contrasts = pairwise_frames[metric].loc[
            pairwise_frames[metric]["method_a"].eq(target)
            | pairwise_frames[metric]["method_b"].eq(target)
        ].copy()
        metric_summary[metric] = {
            "adjusted_mean": float(target_row["adjusted_mean_equal_weight_across_queries"]),
            "cluster_95_ci": [
                float(target_row["cluster_t_95_ci_low"]),
                float(target_row["cluster_t_95_ci_high"]),
            ],
            "rank_of_adjusted_mean": int(adjusted.index[adjusted["method"].eq(target)][0] + 1),
            "holm_significant_pairwise_contrasts": int((contrasts["holm_adjusted_p_value"] < 0.05).sum()),
            "comparisons": int(len(contrasts)),
        }

    student_path = RESULTS / "student_descriptives_inclusive_180.csv"
    student_summary = None
    if student_path.exists():
        student = pd.read_csv(student_path)
        student = student.loc[student["scope"].eq("overall_across_three_queries")].sort_values("mean", ascending=False).reset_index(drop=True)
        if target in set(student["method"]):
            row = student.loc[student["method"].eq(target)].iloc[0]
            student_summary = {
                "mean": float(row["mean"]),
                "rank_of_raw_mean": int(student.index[student["method"].eq(target)][0] + 1),
                "scale": "1-10 list-level student preference score",
            }
    return {
        "method": target,
        "expert_results": metric_summary,
        "student_results": student_summary,
        "interpretation_rule": (
            "Expert 1-8 preference ranks and student 1-10 list scores are analyzed separately and are not directly compared. "
            "A leading expert mean is not interpreted as evidence that model size caused superior performance."
        ),
    }


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw, long, validation = load_expert_data()

    release_long = long.copy()
    release_long["method"] = release_long["method"].astype(str)
    release_long["query_id"] = release_long["query_id"].astype(str)
    if not RELEASE_MODE:
        release_long.to_csv(DATA / "expert_anonymized_mapped.csv", index=False)

    query_counts = (
        raw.groupby("query_id", observed=True)
        .agg(evaluation_blocks=("evaluation_block", "size"), evaluators=("evaluator_id", "nunique"))
        .reindex(QUERY_IDS)
        .reset_index()
    )
    query_counts.to_csv(RESULTS / "expert_query_counts.csv", index=False)
    (RESULTS / "expert_data_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )

    method_desc, query_desc = raw_descriptives(long)
    method_desc.to_csv(RESULTS / "expert_descriptives_by_method.csv", index=False)
    query_desc.to_csv(RESULTS / "expert_descriptives_by_query_method.csv", index=False)

    model_summaries: dict[str, dict] = {}
    adjusted_frames: dict[str, pd.DataFrame] = {}
    pairwise_frames: dict[str, pd.DataFrame] = {}
    for metric in METRICS:
        summary, adjusted, pairwise = fit_gee_metric(long, metric)
        model_summaries[metric] = summary
        adjusted_frames[metric] = adjusted
        pairwise_frames[metric] = pairwise
        adjusted.to_csv(RESULTS / f"expert_adjusted_means_{metric}.csv", index=False)
        pairwise.to_csv(RESULTS / f"expert_pairwise_{metric}.csv", index=False)

    (RESULTS / "expert_gee_models.json").write_text(
        json.dumps(model_summaries, indent=2), encoding="utf-8"
    )
    preference_tie_results(long).to_csv(
        RESULTS / "expert_preference_tie_aware_pairwise.csv", index=False
    )
    agreement_results(long).to_csv(RESULTS / "expert_krippendorff_alpha.csv", index=False)
    (RESULTS / "expert_llama_3_2_1b_focus.json").write_text(
        json.dumps(build_llama_focus(adjusted_frames, pairwise_frames), indent=2),
        encoding="utf-8",
    )
    print("Wrote mapped expert analysis for 110 blocks, 22 evaluators, 11 queries, and 8 methods")


if __name__ == "__main__":
    main()
