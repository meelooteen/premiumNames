from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[1]
ANALYSIS = PACKAGE / "analysis"
RESULTS = PACKAGE / "results"
REPRODUCED = PACKAGE / "reproduced"
METHOD_ORDER = [
    "Cosine",
    "MMR",
    "GPT4o",
    "GPT4o-mini",
    "GPT4",
    "Llama 3.3 70B",
    "Llama 3.2 1B",
    "Llama 3.2 3B",
]


def run_script(filename: str) -> dict:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PACKAGE / "src")
    completed = subprocess.run(
        [sys.executable, str(ANALYSIS / filename)],
        cwd=PACKAGE,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    record = {
        "script": f"analysis/{filename}",
        "return_code": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }
    if completed.returncode:
        raise RuntimeError(json.dumps(record, indent=2))
    return record


def reproduce_objective_diversity_summary() -> None:
    source = pd.read_csv(RESULTS / "objective_diversity_existing_lists.csv")
    rows: list[dict] = []
    for method in METHOD_ORDER:
        values = source.loc[
            source["method_historical_label"].eq(method),
            "objective_intra_list_diversity",
        ].to_numpy(dtype=float)
        if len(values) != 10:
            raise ValueError(f"Expected 10 objective-diversity values for {method}")
        rng = np.random.default_rng(20260806)
        draws = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975])
        rows.append(
            {
                "method_historical_label": method,
                "historical_model_label_retained": True,
                "query_count": len(values),
                "mean_objective_intra_list_diversity": float(values.mean()),
                "sd_across_queries": float(values.std(ddof=1)),
                "bootstrap_95_ci_low": float(low),
                "bootstrap_95_ci_high": float(high),
            }
        )
    pd.DataFrame(rows).to_csv(
        REPRODUCED / "objective_diversity_existing_summary.csv", index=False
    )


def compare_csv(filename: str) -> dict:
    expected_path = RESULTS / filename
    actual_path = REPRODUCED / filename
    if not expected_path.exists() or not actual_path.exists():
        return {
            "file": filename,
            "status": "failed",
            "reason": "expected or reproduced file is missing",
        }
    expected = pd.read_csv(expected_path)
    actual = pd.read_csv(actual_path)
    if list(expected.columns) != list(actual.columns) or expected.shape != actual.shape:
        return {
            "file": filename,
            "status": "failed",
            "expected_shape": list(expected.shape),
            "actual_shape": list(actual.shape),
            "expected_columns": list(expected.columns),
            "actual_columns": list(actual.columns),
        }

    numeric = [
        column
        for column in expected.columns
        if pd.api.types.is_numeric_dtype(expected[column])
        and pd.api.types.is_numeric_dtype(actual[column])
    ]
    nonnumeric = [column for column in expected.columns if column not in numeric]
    nonnumeric_match = all(
        expected[column].fillna("<NA>").astype(str).equals(
            actual[column].fillna("<NA>").astype(str)
        )
        for column in nonnumeric
    )
    max_difference = 0.0
    numeric_match = True
    for column in numeric:
        left = expected[column].to_numpy(dtype=float)
        right = actual[column].to_numpy(dtype=float)
        if not np.allclose(left, right, rtol=1e-10, atol=1e-10, equal_nan=True):
            numeric_match = False
        finite = np.isfinite(left) & np.isfinite(right)
        if finite.any():
            max_difference = max(max_difference, float(np.max(np.abs(left[finite] - right[finite]))))
    passed = nonnumeric_match and numeric_match
    return {
        "file": filename,
        "status": "passed" if passed else "failed",
        "rows": len(expected),
        "numeric_columns": numeric,
        "maximum_absolute_numeric_difference": max_difference,
        "nonnumeric_columns_match": nonnumeric_match,
    }


def main() -> None:
    marker = PACKAGE / ".release-package"
    if not marker.exists():
        raise RuntimeError(
            "This orchestrator must be run from the prepared public release package."
        )
    if REPRODUCED.exists():
        shutil.rmtree(REPRODUCED)
    REPRODUCED.mkdir(parents=True)

    executions = [run_script("verify_source_materials.py")]
    for script in [
        "human_no_input_analysis.py",
        "expert_mapped_analysis.py",
        "generation_baseline_reanalysis.py",
        "recompute_retrieval_metrics_release.py",
        "prepare_final_retrieval_results.py",
    ]:
        executions.append(run_script(script))
    reproduce_objective_diversity_summary()

    comparison_files = [
        "student_descriptives_inclusive_180.csv",
        "student_pairwise_inclusive_180.csv",
        "student_descriptives_deduplicated_179_sensitivity.csv",
        "student_pairwise_deduplicated_179_sensitivity.csv",
        "expert_query_counts.csv",
        "expert_descriptives_by_method.csv",
        "expert_descriptives_by_query_method.csv",
        "expert_adjusted_means_ordinal.csv",
        "expert_adjusted_means_relevance.csv",
        "expert_adjusted_means_variety.csv",
        "expert_pairwise_ordinal.csv",
        "expert_pairwise_relevance.csv",
        "expert_pairwise_variety.csv",
        "expert_preference_tie_aware_pairwise.csv",
        "expert_krippendorff_alpha.csv",
        "generation_baseline_candidate_flow.csv",
        "generation_baseline_cost_and_probability.csv",
        "generation_baseline_hit_evidence.csv",
        "retrieval_metrics_by_query.csv",
        "retrieval_metrics_summary.csv",
        "retrieval_metrics_baseline_pairwise.csv",
        "retrieval_primary_baselines_table.csv",
        "retrieval_lambda_sensitivity_table.csv",
        "retrieval_depth_sensitivity_table.csv",
        "retrieval_key_pairwise_comparisons_table.csv",
        "objective_diversity_existing_summary.csv",
    ]
    comparisons = [compare_csv(filename) for filename in comparison_files]
    failed = [item for item in comparisons if item["status"] != "passed"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "package_root": str(PACKAGE),
        "network_or_api_calls": False,
        "executions": executions,
        "comparisons": comparisons,
        "summary": {
            "files_compared": len(comparisons),
            "passed": len(comparisons) - len(failed),
            "failed": len(failed),
            "status": "passed" if not failed else "failed",
        },
    }
    (REPRODUCED / "reproduction_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if failed:
        raise RuntimeError(
            "Release reproduction differed from frozen results: "
            + ", ".join(item["file"] for item in failed)
        )
    print(
        f"Release reproduction passed: {len(comparisons)} files matched the frozen results."
    )


if __name__ == "__main__":
    main()
