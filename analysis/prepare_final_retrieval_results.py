from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RELEASE_MODE = (PACKAGE_ROOT / ".release-package").exists()
if RELEASE_MODE:
    SOURCE_RESULTS = PACKAGE_ROOT / "results"
    RESULTS = PACKAGE_ROOT / "reproduced"
    NOTE_OUTPUT = RESULTS / "final_retrieval_results_for_manuscript.md"
else:
    ROOT = Path(__file__).resolve().parents[2]
    REVISION = ROOT / "revision1"
    SOURCE_RESULTS = REVISION / "results"
    RESULTS = REVISION / "results"
    NOTE_OUTPUT = REVISION / "final_retrieval_results_for_manuscript.md"


def result_input(filename: str) -> Path:
    regenerated = RESULTS / filename
    if RELEASE_MODE and regenerated.exists():
        return regenerated
    return SOURCE_RESULTS / filename


BASELINE_ORDER = [
    "OpenAI complete cosine retrieval",
    "BGE expanded descriptions + expanded query",
    "BGE expanded descriptions + original query",
    "BGE raw domain names + expanded query",
    "BGE raw domain names + original query",
    "BM25 expanded descriptions + original query",
    "BM25 raw domain names + original query",
]

BASELINE_LABELS = {
    "OpenAI complete cosine retrieval": "OpenAI complete retrieval",
    "BGE expanded descriptions + expanded query": "BGE expanded descriptions + expanded query",
    "BGE expanded descriptions + original query": "BGE expanded descriptions + original query",
    "BGE raw domain names + expanded query": "BGE raw domain names + expanded query",
    "BGE raw domain names + original query": "BGE raw domain names + original query",
    "BM25 expanded descriptions + original query": "BM25 expanded descriptions + original query",
    "BM25 raw domain names + original query": "BM25 raw domain names + original query",
}


def metric_row(summary: pd.DataFrame, condition: str, metric: str) -> pd.Series | None:
    selected = summary.loc[
        summary["condition"].eq(condition) & summary["metric"].eq(metric)
    ]
    if selected.empty:
        return None
    if len(selected) != 1:
        raise ValueError(f"Expected one row for {condition!r}, {metric!r}")
    return selected.iloc[0]


def format_estimate(row: pd.Series | None) -> str:
    if row is None:
        return "N/A"
    return (
        f"{float(row['mean']):.3f} "
        f"[{float(row['bootstrap_95_ci_low']):.3f}, "
        f"{float(row['bootstrap_95_ci_high']):.3f}]"
    )


def numeric_estimate(row: pd.Series | None, prefix: str) -> dict[str, float | None]:
    if row is None:
        return {
            prefix: None,
            f"{prefix}_ci_low": None,
            f"{prefix}_ci_high": None,
        }
    return {
        prefix: float(row["mean"]),
        f"{prefix}_ci_low": float(row["bootstrap_95_ci_low"]),
        f"{prefix}_ci_high": float(row["bootstrap_95_ci_high"]),
    }


def pairwise_row(
    pairwise: pd.DataFrame, metric: str, method_a: str, method_b: str
) -> pd.Series:
    direct = pairwise.loc[
        pairwise["metric"].eq(metric)
        & pairwise["method_a"].eq(method_a)
        & pairwise["method_b"].eq(method_b)
    ]
    if len(direct) == 1:
        row = direct.iloc[0].copy()
        row["comparison"] = f"{method_b} minus {method_a}"
        return row
    reverse = pairwise.loc[
        pairwise["metric"].eq(metric)
        & pairwise["method_a"].eq(method_b)
        & pairwise["method_b"].eq(method_a)
    ]
    if len(reverse) != 1:
        raise ValueError(f"Missing pairwise comparison: {method_a!r}, {method_b!r}")
    row = reverse.iloc[0].copy()
    for column in [
        "mean_difference_b_minus_a",
        "paired_effect_dz",
        "paired_bootstrap_95_ci_low",
        "paired_bootstrap_95_ci_high",
    ]:
        row[column] = -float(row[column])
    low = float(row["paired_bootstrap_95_ci_high"])
    high = float(row["paired_bootstrap_95_ci_low"])
    row["paired_bootstrap_95_ci_low"] = low
    row["paired_bootstrap_95_ci_high"] = high
    row["comparison"] = f"{method_b} minus {method_a}"
    return row


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(result_input("retrieval_metrics_summary.csv"))
    pairwise = pd.read_csv(result_input("retrieval_metrics_baseline_pairwise.csv"))
    lambda_objective = pd.read_csv(result_input("retrieval_bge_depth_lambda_summary.csv"))
    stability = pd.read_csv(result_input("retrieval_bge_depth_top10_stability_summary.csv"))
    adjudication = json.loads(
        result_input("adjudication_finalization_summary.json").read_text(encoding="utf-8")
    )

    primary_rows: list[dict] = []
    primary_formatted_rows: list[dict] = []
    metric_map = {
        "nDCG@10": "ndcg_at_10",
        "precision@10": "precision_at_10",
        "pooled MAP@100": "pooled_map_at_100",
        "pooled relative recall@50": "pooled_relative_recall_at_50",
        "pooled relative recall@100": "pooled_relative_recall_at_100",
        "pooled relative recall@200": "pooled_relative_recall_at_200",
    }
    for condition in BASELINE_ORDER:
        row: dict[str, str | float | None] = {
            "condition": condition,
            "method": BASELINE_LABELS[condition],
        }
        formatted: dict[str, str] = {"Method": BASELINE_LABELS[condition]}
        for metric, prefix in metric_map.items():
            selected = metric_row(summary, condition, metric)
            row.update(numeric_estimate(selected, prefix))
            formatted[metric] = format_estimate(selected)
        primary_rows.append(row)
        primary_formatted_rows.append(formatted)
    primary = pd.DataFrame(primary_rows)
    primary_formatted = pd.DataFrame(primary_formatted_rows)
    primary.to_csv(RESULTS / "retrieval_primary_baselines_table.csv", index=False)

    lambda_rows: list[dict] = []
    lambda_formatted_rows: list[dict] = []
    for lambda_value in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
        condition = f"BGE MMR k=100 lambda={lambda_value:.1f}"
        ndcg = metric_row(summary, condition, "nDCG@10")
        precision = metric_row(summary, condition, "precision@10")
        objective = lambda_objective.loc[
            lambda_objective["candidate_depth"].eq(100)
            & lambda_objective["method"].eq("MMR")
            & lambda_objective["lambda"].eq(lambda_value)
        ]
        if len(objective) != 1:
            raise ValueError(f"Missing objective row for lambda={lambda_value}")
        objective_row = objective.iloc[0]
        numeric = {
            "candidate_depth": 100,
            "lambda": lambda_value,
            **numeric_estimate(ndcg, "ndcg_at_10"),
            **numeric_estimate(precision, "precision_at_10"),
            "mean_query_similarity": float(objective_row["mean_query_similarity"]),
            "mean_objective_diversity": float(objective_row["mean_objective_diversity"]),
        }
        lambda_rows.append(numeric)
        lambda_formatted_rows.append(
            {
                "Lambda": f"{lambda_value:.1f}",
                "nDCG@10 [95% CI]": format_estimate(ndcg),
                "Precision@10 [95% CI]": format_estimate(precision),
                "Mean query similarity": f"{numeric['mean_query_similarity']:.3f}",
                "Objective diversity": f"{numeric['mean_objective_diversity']:.3f}",
            }
        )
    lambda_table = pd.DataFrame(lambda_rows)
    lambda_formatted = pd.DataFrame(lambda_formatted_rows)
    lambda_table.to_csv(RESULTS / "retrieval_lambda_sensitivity_table.csv", index=False)

    depth_rows: list[dict] = []
    depth_formatted_rows: list[dict] = []
    for depth in [50, 100, 200]:
        condition = f"BGE MMR k={depth} lambda=0.7"
        ndcg = metric_row(summary, condition, "nDCG@10")
        precision = metric_row(summary, condition, "precision@10")
        objective = lambda_objective.loc[
            lambda_objective["candidate_depth"].eq(depth)
            & lambda_objective["method"].eq("MMR")
            & lambda_objective["lambda"].eq(0.7)
        ]
        overlap = stability.loc[
            stability["candidate_depth"].eq(depth)
            & stability["method"].eq("MMR")
            & stability["lambda"].eq(0.7)
        ]
        if len(objective) != 1 or len(overlap) != 1:
            raise ValueError(f"Missing depth-sensitivity row for k={depth}")
        objective_row = objective.iloc[0]
        overlap_row = overlap.iloc[0]
        numeric = {
            "candidate_depth": depth,
            **numeric_estimate(ndcg, "ndcg_at_10"),
            **numeric_estimate(precision, "precision_at_10"),
            "mean_query_similarity": float(objective_row["mean_query_similarity"]),
            "mean_objective_diversity": float(objective_row["mean_objective_diversity"]),
            "mean_top_10_overlap_with_k_100": float(overlap_row["mean_top10_overlap"]),
            "mean_top_10_jaccard_with_k_100": float(overlap_row["mean_top10_jaccard"]),
        }
        depth_rows.append(numeric)
        depth_formatted_rows.append(
            {
                "Candidate depth": depth,
                "nDCG@10 [95% CI]": format_estimate(ndcg),
                "Precision@10 [95% CI]": format_estimate(precision),
                "Objective diversity": f"{numeric['mean_objective_diversity']:.3f}",
                "Mean top-10 overlap with k=100": f"{numeric['mean_top_10_overlap_with_k_100']:.1f}",
            }
        )
    depth_table = pd.DataFrame(depth_rows)
    depth_formatted = pd.DataFrame(depth_formatted_rows)
    depth_table.to_csv(RESULTS / "retrieval_depth_sensitivity_table.csv", index=False)

    comparisons = [
        (
            "OpenAI complete cosine retrieval",
            "BGE expanded descriptions + expanded query",
        ),
        (
            "BGE raw domain names + original query",
            "BGE expanded descriptions + original query",
        ),
        (
            "BGE expanded descriptions + original query",
            "BGE expanded descriptions + expanded query",
        ),
        (
            "BGE raw domain names + original query",
            "BGE expanded descriptions + expanded query",
        ),
        (
            "BM25 raw domain names + original query",
            "BM25 expanded descriptions + original query",
        ),
    ]
    key_pairwise_rows: list[dict] = []
    for method_a, method_b in comparisons:
        selected = pairwise_row(pairwise, "nDCG@10", method_a, method_b)
        key_pairwise_rows.append(
            {
                "metric": "nDCG@10",
                "comparison": selected["comparison"],
                "mean_difference": float(selected["mean_difference_b_minus_a"]),
                "paired_effect_dz": float(selected["paired_effect_dz"]),
                "paired_bootstrap_95_ci_low": float(
                    selected["paired_bootstrap_95_ci_low"]
                ),
                "paired_bootstrap_95_ci_high": float(
                    selected["paired_bootstrap_95_ci_high"]
                ),
                "exact_sign_flip_raw_p_value": float(
                    selected["exact_sign_flip_raw_p_value"]
                ),
                "holm_adjusted_p_value": float(selected["holm_adjusted_p_value"]),
            }
        )
    key_pairwise = pd.DataFrame(key_pairwise_rows)
    key_pairwise.to_csv(
        RESULTS / "retrieval_key_pairwise_comparisons_table.csv", index=False
    )

    result_summary = {
        "annotation": adjudication,
        "metric_interpretation": {
            "ndcg_at_10_and_precision_at_10": "Exact for the frozen pool because every evaluated top-10 candidate was judged.",
            "pooled_map_and_relative_recall": "Pool-based metrics over judged candidates; they are not exhaustive recall over the full inventory.",
        },
        "primary_findings": {
            "highest_mean_top_10_condition": "OpenAI complete cosine retrieval",
            "highest_mean_ndcg_at_10": float(
                primary.loc[
                    primary["condition"].eq("OpenAI complete cosine retrieval"),
                    "ndcg_at_10",
                ].item()
            ),
            "highest_mean_precision_at_10": float(
                primary.loc[
                    primary["condition"].eq("OpenAI complete cosine retrieval"),
                    "precision_at_10",
                ].item()
            ),
            "openai_vs_bge_complete_ndcg_holm_adjusted_p": float(
                key_pairwise.loc[
                    key_pairwise["comparison"].str.contains(
                        "BGE expanded descriptions \\+ expanded query minus OpenAI"
                    ),
                    "holm_adjusted_p_value",
                ].item()
            ),
            "bge_complete_relative_recall_at_100": float(
                primary.loc[
                    primary["condition"].eq(
                        "BGE expanded descriptions + expanded query"
                    ),
                    "pooled_relative_recall_at_100",
                ].item()
            ),
            "bge_complete_relative_recall_at_200": float(
                primary.loc[
                    primary["condition"].eq(
                        "BGE expanded descriptions + expanded query"
                    ),
                    "pooled_relative_recall_at_200",
                ].item()
            ),
        },
        "interpretive_limits": [
            "There are ten computational query scenarios.",
            "Do not interpret nonsignificant differences as proof of equivalence.",
            "Do not call pooled relative recall exhaustive inventory recall.",
            "The historical participant studies rated complete recommendation lists; the new judgments evaluate individual retrieved candidates.",
        ],
    }
    (RESULTS / "final_retrieval_results_summary.json").write_text(
        json.dumps(result_summary, indent=2), encoding="utf-8"
    )

    primary_display = primary_formatted.rename(
        columns={
            "nDCG@10": "nDCG@10 [95% CI]",
            "precision@10": "P@10 [95% CI]",
            "pooled MAP@100": "Pooled MAP@100 [95% CI]",
            "pooled relative recall@50": "Pooled RR@50 [95% CI]",
            "pooled relative recall@100": "Pooled RR@100 [95% CI]",
            "pooled relative recall@200": "Pooled RR@200 [95% CI]",
        }
    )
    manuscript = f"""# Final Retrieval Results for Manuscript and Reviewer Response

## Annotation outcome

The first-stage evaluation used a frozen pool of {adjudication['frozen_pool_pairs']:,} unique query-candidate pairs. One industry employee assessor and one manuscript author scored each candidate independently on a three-level relevance scale. The two assessors assigned the same score to {adjudication['matching_independent_scores_accepted']:,} candidates and disagreed on {adjudication['disagreements_resolved']:,}. Ordinal Krippendorff alpha before adjudication was {adjudication['ordinal_krippendorff_alpha_before_adjudication']:.3f}. The disagreements were resolved in the blinded adjudication workbook, which did not expose retrieval condition or rank. The final judgments contain {adjudication['final_score_counts']['0']} scores of 0, {adjudication['final_score_counts']['1']} scores of 1, and {adjudication['final_score_counts']['2']} scores of 2.

Every candidate appearing in an evaluated top-10 list was judged, so nDCG@10 and precision@10 are directly supported by the frozen pool. MAP@100 and relative recall at depths 50, 100, and 200 are pool-based metrics: unjudged candidates are not treated as known relevant, and relative recall uses the relevant candidates identified anywhere in the pooled judgments as its denominator. These values must therefore be described as pooled MAP and pooled relative recall, not exhaustive recall over the full inventory.

## Primary first-stage baselines

Values are means across ten query scenarios; brackets contain query-bootstrap 95% confidence intervals. `N/A` means that the retained ranking did not reach the requested depth.

{markdown_table(primary_display)}

The OpenAI complete retrieval condition had the highest mean top-10 relevance, with nDCG@10 = {primary.loc[primary['condition'].eq('OpenAI complete cosine retrieval'), 'ndcg_at_10'].item():.3f} and precision@10 = {primary.loc[primary['condition'].eq('OpenAI complete cosine retrieval'), 'precision_at_10'].item():.3f}. The corresponding BGE complete condition reached nDCG@10 = {primary.loc[primary['condition'].eq('BGE expanded descriptions + expanded query'), 'ndcg_at_10'].item():.3f} and precision@10 = {primary.loc[primary['condition'].eq('BGE expanded descriptions + expanded query'), 'precision_at_10'].item():.3f}. Their paired nDCG@10 difference was not significant after Holm correction (raw exact sign-flip p = {key_pairwise.iloc[0]['exact_sign_flip_raw_p_value']:.4f}, adjusted p = {key_pairwise.iloc[0]['holm_adjusted_p_value']:.4f}), so the mean ordering should not be stated as a general superiority result.

The ablations nevertheless show that semantic expansion matters. Expanded-description BM25 produced nDCG@10 = {primary.loc[primary['condition'].eq('BM25 expanded descriptions + original query'), 'ndcg_at_10'].item():.3f}, compared with {primary.loc[primary['condition'].eq('BM25 raw domain names + original query'), 'ndcg_at_10'].item():.3f} for raw-name BM25 (Holm-adjusted p = {key_pairwise.iloc[4]['holm_adjusted_p_value']:.4f}). For BGE, the complete expanded-description and expanded-query condition exceeded the raw-name/original-query condition by {key_pairwise.iloc[3]['mean_difference']:.3f} nDCG@10 (Holm-adjusted p = {key_pairwise.iloc[3]['holm_adjusted_p_value']:.4f}). The separate mean gains from description expansion with the original query and from query expansion with expanded descriptions did not remain significant after correcting all baseline comparisons.

The complete BGE condition's pooled relative recall increased from {primary.loc[primary['condition'].eq('BGE expanded descriptions + expanded query'), 'pooled_relative_recall_at_50'].item():.3f} at depth 50 to {primary.loc[primary['condition'].eq('BGE expanded descriptions + expanded query'), 'pooled_relative_recall_at_100'].item():.3f} at depth 100 and {primary.loc[primary['condition'].eq('BGE expanded descriptions + expanded query'), 'pooled_relative_recall_at_200'].item():.3f} at depth 200. This is the direct evidence that deeper first-stage retrieval surfaces additional judged-relevant candidates.

## MMR lambda sensitivity at candidate depth 100

{markdown_table(lambda_formatted)}

Increasing lambda from 0.0 to 1.0 increased mean judged relevance while reducing objective diversity. At the original lambda value of 0.7, nDCG@10 was {lambda_table.loc[lambda_table['lambda'].eq(0.7), 'ndcg_at_10'].item():.3f} and objective diversity was {lambda_table.loc[lambda_table['lambda'].eq(0.7), 'mean_objective_diversity'].item():.3f}; at lambda 1.0, which is equivalent to direct cosine ordering, these values were {lambda_table.loc[lambda_table['lambda'].eq(1.0), 'ndcg_at_10'].item():.3f} and {lambda_table.loc[lambda_table['lambda'].eq(1.0), 'mean_objective_diversity'].item():.3f}, respectively. The results support presenting lambda = 0.7 as a relevance-diversity compromise used in the original study, not as an empirically optimal value for every query.

## Retrieval-depth sensitivity for MMR at lambda 0.7

{markdown_table(depth_formatted)}

The top-10 MMR list at lambda 0.7 was stable around the original depth of 100: depth 50 shared a mean of {depth_table.loc[depth_table['candidate_depth'].eq(50), 'mean_top_10_overlap_with_k_100'].item():.1f} of ten names with depth 100, and depth 200 shared {depth_table.loc[depth_table['candidate_depth'].eq(200), 'mean_top_10_overlap_with_k_100'].item():.1f}. The judged relevance and objective-diversity means were also similar across these depths. Direct cosine top-10 retrieval is unchanged by candidate depth because it always selects the first ten candidates from the same ranking.

## Reporting limits

- The retrieval analysis uses ten computational query scenarios and should not be generalized to every business category.
- The new candidate-level judgments answer the reviewers' first-stage retrieval question; they do not replace the historical expert and student list-level evaluations.
- Nonsignificant comparisons are not evidence of equivalence.
- Pooled relative recall is defined against the relevant candidates found in the frozen judgment pool, not against all relevant domain names in the 30,000-name inventory.
"""
    NOTE_OUTPUT.write_text(manuscript, encoding="utf-8")
    print("Prepared final retrieval tables and manuscript-ready result notes")


if __name__ == "__main__":
    main()
