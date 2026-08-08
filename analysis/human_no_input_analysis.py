from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RELEASE_MODE = (PACKAGE_ROOT / ".release-package").exists()
if RELEASE_MODE:
    ROOT = PACKAGE_ROOT
    RESULTS = ROOT / "reproduced"
    DATA = ROOT / "data"
else:
    ROOT = Path(__file__).resolve().parents[2]
    RESULTS = ROOT / "revision1" / "results"
    DATA = ROOT / "revision1" / "data"
SEED = 20260806
METHODS = {
    1: "Cosine",
    2: "MMR",
    3: "GPT-4o",
    4: "GPT-4o-mini",
    5: "GPT-4",
    6: "Llama 3.3 70B",
    7: "Llama 3.2 1B",
    8: "Llama 3.2 3B",
}


def cluster_bootstrap_ci(frame: pd.DataFrame, cluster: str, value: str, draws: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    groups = [group[value].to_numpy() for _, group in frame.groupby(cluster)]
    estimates = np.empty(draws)
    for index in range(draws):
        sampled = rng.integers(0, len(groups), len(groups))
        estimates[index] = np.concatenate([groups[item] for item in sampled]).mean()
    return tuple(float(value) for value in np.quantile(estimates, [0.025, 0.975]))


def expert_descriptives() -> None:
    mapped_path = DATA / "expert_anonymized_mapped.csv"
    if not mapped_path.exists():
        raise FileNotFoundError(
            "Run expert_mapped_analysis.py before the combined human analysis."
        )
    mapped = pd.read_csv(mapped_path)
    source_note = {
        "source_workbook": "historical_source/testData/results.xlsx",
        "mapped_release_data": str(mapped_path.relative_to(ROOT)),
        "evaluators": int(mapped["evaluator_id"].nunique()),
        "evaluation_blocks": int(mapped["evaluation_block"].nunique()),
        "queries": int(mapped["query_id"].nunique()),
        "query_mapping_status": "complete",
        "analysis_status": "complete in expert_mapped_analysis.py outputs",
        "list_randomization": "confirmed by author; stored columns are decoded to method identity",
        "no_personal_information_exported": True,
    }
    (RESULTS / "expert_no_input_status.json").write_text(json.dumps(source_note, indent=2), encoding="utf-8")


def prepare_student(drop_exact_duplicates: bool) -> tuple[pd.DataFrame, dict]:
    if RELEASE_MODE:
        filename = (
            "student_anonymized_complete_179_sensitivity.csv"
            if drop_exact_duplicates
            else "student_anonymized_complete_180.csv"
        )
        long = pd.read_csv(DATA / filename)
        return long, {
            "source": f"data/{filename}",
            "complete_rows_used": int(long["respondent_id"].nunique()),
            "drop_exact_duplicates": drop_exact_duplicates,
            "release_mode": True,
        }
    raw = pd.read_csv(ROOT / "genpop" / "raw.csv")
    rating_columns = [column for column in raw if re.fullmatch(r"q\d+_list\d+", column)]
    submissions = raw[raw["_subject"].eq("Domain Name Evaluation Results")].copy()
    complete_mask = submissions[rating_columns].notna().all(axis=1)
    complete = submissions.loc[complete_mask].copy()
    duplicate_mask = complete.duplicated(subset=["_date_header", *rating_columns], keep="first")
    if drop_exact_duplicates:
        complete = complete.loc[~duplicate_mask].copy()
    complete = complete.reset_index(drop=True)
    complete["respondent_id"] = [f"S{index:03d}" for index in range(1, len(complete) + 1)]
    rows: list[dict] = []
    for _, row in complete.iterrows():
        for query_number in range(1, 4):
            for method_number, method in METHODS.items():
                rows.append(
                    {
                        "respondent_id": row["respondent_id"],
                        "query": f"Q{query_number}",
                        "method_number": method_number,
                        "method": method,
                        "score": float(row[f"q{query_number}_list{method_number}"]),
                    }
                )
    note = {
        "raw_rows": len(raw),
        "form_submission_rows": len(submissions),
        "complete_rows_before_duplicate_sensitivity": int(complete_mask.sum()),
        "exact_duplicate_complete_rows_detected": int(duplicate_mask.sum()),
        "complete_rows_used": len(complete),
        "drop_exact_duplicates": drop_exact_duplicates,
    }
    return pd.DataFrame(rows), note


def student_analysis(long: pd.DataFrame, label: str) -> dict:
    descriptive_rows: list[dict] = []
    for (query, method), group in long.groupby(["query", "method"], sort=False):
        low, high = cluster_bootstrap_ci(group, "respondent_id", "score")
        descriptive_rows.append(
            {
                "analysis": label,
                "scope": query,
                "method": method,
                "n": len(group),
                "mean": group["score"].mean(),
                "sd": group["score"].std(ddof=1),
                "bootstrap_95_ci_low": low,
                "bootstrap_95_ci_high": high,
            }
        )
    for method, group in long.groupby("method", sort=False):
        respondent_means = group.groupby("respondent_id", as_index=False)["score"].mean()
        low, high = cluster_bootstrap_ci(respondent_means, "respondent_id", "score")
        descriptive_rows.append(
            {
                "analysis": label,
                "scope": "overall_across_three_queries",
                "method": method,
                "n": len(group),
                "mean": group["score"].mean(),
                "sd": group["score"].std(ddof=1),
                "bootstrap_95_ci_low": low,
                "bootstrap_95_ci_high": high,
            }
        )
    pd.DataFrame(descriptive_rows).to_csv(RESULTS / f"student_descriptives_{label}.csv", index=False)

    frame = long.copy()
    frame["method"] = pd.Categorical(frame["method"], list(METHODS.values()), ordered=True)
    frame["query"] = pd.Categorical(frame["query"], ["Q1", "Q2", "Q3"], ordered=True)
    model = smf.gee(
        "score ~ C(method) * C(query)",
        groups="respondent_id",
        data=frame,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    fit = model.fit(cov_type="bias_reduced", maxiter=200)
    wald_table = fit.wald_test_terms(skip_single=False).table
    omnibus_wald = {}
    for term in ["C(method)", "C(query)", "C(method):C(query)"]:
        row = wald_table.loc[term]
        omnibus_wald[term] = {
            "chi_square": float(np.asarray(row["statistic"]).squeeze()),
            "df": int(row["df_constraint"]),
            "p_value": float(np.asarray(row["pvalue"]).squeeze()),
        }

    respondent_method = (
        long.groupby(["respondent_id", "method"], as_index=False)["score"].mean()
        .pivot(index="respondent_id", columns="method", values="score")
    )
    pairwise: list[dict] = []
    for first, second in combinations(METHODS.values(), 2):
        difference = respondent_method[second] - respondent_method[first]
        result = stats.ttest_1samp(difference, 0.0)
        pairwise.append(
            {
                "analysis": label,
                "method_a": first,
                "method_b": second,
                "mean_difference_b_minus_a": difference.mean(),
                "paired_effect_dz": difference.mean() / difference.std(ddof=1),
                "raw_p_value": result.pvalue,
            }
        )
    adjusted = multipletests([row["raw_p_value"] for row in pairwise], method="holm")[1]
    for row, value in zip(pairwise, adjusted, strict=True):
        row["holm_adjusted_p_value"] = value
    pd.DataFrame(pairwise).to_csv(RESULTS / f"student_pairwise_{label}.csv", index=False)

    return {
        "analysis": label,
        "formula": "score ~ method * query",
        "cluster": "respondent_id",
        "family": "Gaussian GEE",
        "working_correlation": "exchangeable",
        "covariance": "bias-reduced robust",
        "observations": int(fit.nobs),
        "respondents": int(long["respondent_id"].nunique()),
        "converged": bool(fit.converged),
        "omnibus_wald": omnibus_wald,
        "parameters": {key: float(value) for key, value in fit.params.items()},
        "standard_errors": {key: float(value) for key, value in fit.bse.items()},
        "p_values": {key: float(value) for key, value in fit.pvalues.items()},
        "instructions_interpretation": (
            "Each score is a list-level 1-10 evaluation after comparing all eight lists for a query; "
            "it is not an individual-domain score or strict rank."
        ),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    expert_descriptives()
    summaries: list[dict] = []
    notes: list[dict] = []
    for drop, label in [(False, "inclusive_180"), (True, "deduplicated_179_sensitivity")]:
        long, note = prepare_student(drop)
        output_name = (
            "student_anonymized_complete_179_sensitivity.csv"
            if drop
            else "student_anonymized_complete_180.csv"
        )
        if not RELEASE_MODE:
            long.to_csv(DATA / output_name, index=False)
        summaries.append(student_analysis(long, label))
        notes.append(note)
    payload = {
        "status": "student analysis complete with confirmed presentation order and duplicate sensitivity",
        "data_handling": notes,
        "models": summaries,
        "primary_until_duplicate_provenance_is_confirmed": "inclusive_180",
        "all_eight_methods_retained": True,
    }
    (RESULTS / "human_no_input_analysis.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("Wrote mapped expert status and student analyses")


if __name__ == "__main__":
    main()
