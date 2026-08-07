from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
ANNOTATION = REVISION / "annotation"
DATA = REVISION / "data"
RESULTS = REVISION / "results"

from score_author_qrels import (  # noqa: E402
    paired_baseline_comparisons,
    paired_bootstrap_summary,
    read_ratings,
    score_rankings,
)


INDUSTRY_WORKBOOK = (
    ANNOTATION / "retrieval_relevance_industry_expert_mobile_repair_filled.xlsx"
)
AUTHOR_WORKBOOK = ANNOTATION / "retrieval_relevance_author_mobile_repair.xlsx"
ADJUDICATION_WORKBOOK = (
    ANNOTATION / "retrieval_relevance_adjudication_mobile_repair.xlsx"
)


def read_adjudication() -> pd.DataFrame:
    frame = pd.read_excel(ADJUDICATION_WORKBOOK, sheet_name="Disagreements")
    expected = {
        "Candidate ID",
        "Query ID",
        "Domain name",
        "Industry employee score",
        "Author score",
        "Final relevance (0-2)",
    }
    if not expected.issubset(frame.columns):
        raise ValueError("The adjudication workbook is missing required columns")
    frame = frame.rename(
        columns={
            "Candidate ID": "candidate_id",
            "Query ID": "query_id",
            "Domain name": "domain_name",
            "Industry employee score": "industry_employee_score",
            "Author score": "author_score",
            "Final relevance (0-2)": "relevance",
        }
    )
    if frame["candidate_id"].duplicated().any():
        raise ValueError("The adjudication workbook contains duplicate Candidate IDs")
    frame["relevance"] = pd.to_numeric(frame["relevance"], errors="raise")
    if frame["relevance"].isna().any() or not frame["relevance"].isin([0, 1, 2]).all():
        raise ValueError("Every adjudicated relevance score must be 0, 1, or 2")
    for column in ["industry_employee_score", "author_score", "relevance"]:
        frame[column] = frame[column].astype(int)
    return frame[
        [
            "candidate_id",
            "query_id",
            "domain_name",
            "industry_employee_score",
            "author_score",
            "relevance",
        ]
    ]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    industry = read_ratings(INDUSTRY_WORKBOOK).rename(
        columns={"relevance": "industry_employee_score"}
    )
    author = read_ratings(AUTHOR_WORKBOOK).rename(
        columns={"relevance": "author_score"}
    )
    independent = industry.merge(
        author,
        on=["candidate_id", "query_id", "domain_name"],
        validate="one_to_one",
    )
    matching = independent.loc[
        independent["industry_employee_score"].eq(independent["author_score"])
    ].copy()
    disagreements = independent.loc[
        independent["industry_employee_score"].ne(independent["author_score"])
    ].copy()
    adjudicated = read_adjudication()

    expected_ids = set(disagreements["candidate_id"])
    adjudicated_ids = set(adjudicated["candidate_id"])
    if adjudicated_ids != expected_ids:
        raise ValueError(
            "Adjudication Candidate IDs do not exactly match the independent disagreements"
        )
    verification = disagreements.merge(
        adjudicated,
        on=["candidate_id", "query_id", "domain_name"],
        suffixes=("_source", "_adjudicated"),
        validate="one_to_one",
    )
    for column in ["industry_employee_score", "author_score"]:
        if not verification[f"{column}_source"].eq(
            verification[f"{column}_adjudicated"]
        ).all():
            raise ValueError(f"Adjudication changed the original {column} column")

    matching["relevance"] = matching["industry_employee_score"]
    final = pd.concat(
        [
            matching[["candidate_id", "query_id", "domain_name", "relevance"]],
            adjudicated[["candidate_id", "query_id", "domain_name", "relevance"]],
        ],
        ignore_index=True,
    ).sort_values(["query_id", "candidate_id"])
    pool = pd.read_csv(DATA / "annotation_candidates_public.csv")
    if set(final["candidate_id"]) != set(pool["candidate_id"]):
        raise ValueError("Final qrels do not exactly cover the frozen annotation pool")
    if len(final) != len(pool) or final["candidate_id"].duplicated().any():
        raise ValueError("Final qrels must contain one row per frozen-pool candidate")
    final["relevance"] = final["relevance"].astype(int)
    final.to_csv(DATA / "final_relevance_qrels.csv", index=False)

    metrics = score_rankings(final)
    top_10 = metrics.loc[metrics["depth"].eq(10)]
    if not np.allclose(top_10["judged_fraction_at_depth"], 1.0):
        raise ValueError("The final qrels do not cover every evaluated top-10 result")
    metrics.to_csv(RESULTS / "retrieval_metrics_by_query.csv", index=False)
    paired_bootstrap_summary(metrics).to_csv(
        RESULTS / "retrieval_metrics_summary.csv", index=False
    )
    paired_baseline_comparisons(metrics).to_csv(
        RESULTS / "retrieval_metrics_baseline_pairwise.csv", index=False
    )

    resolution = adjudicated.copy()
    resolution["selected_industry_employee_score"] = resolution["relevance"].eq(
        resolution["industry_employee_score"]
    )
    resolution["selected_author_score"] = resolution["relevance"].eq(
        resolution["author_score"]
    )
    resolution["selected_intermediate_score"] = ~(
        resolution["selected_industry_employee_score"]
        | resolution["selected_author_score"]
    )
    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_pool_pairs": int(len(final)),
        "matching_independent_scores_accepted": int(len(matching)),
        "disagreements_resolved": int(len(adjudicated)),
        "ordinal_krippendorff_alpha_before_adjudication": json.loads(
            (RESULTS / "assessor_rating_agreement.json").read_text(encoding="utf-8")
        )["krippendorff_alpha_ordinal"],
        "final_score_counts": {
            str(int(key)): int(value)
            for key, value in final["relevance"].value_counts().sort_index().items()
        },
        "resolved_to_industry_employee_score": int(
            resolution["selected_industry_employee_score"].sum()
        ),
        "resolved_to_author_score": int(resolution["selected_author_score"].sum()),
        "resolved_to_intermediate_score": int(
            resolution["selected_intermediate_score"].sum()
        ),
        "all_evaluated_top_10_candidates_judged": True,
        "annotation_pool_changed_after_issue": False,
    }
    (RESULTS / "adjudication_finalization_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
