from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
RESULTS = REVISION / "results"
DATA = REVISION / "data"
sys.path.insert(0, str(REVISION / "src"))

from domain_name_recommender.core import (  # noqa: E402
    METHOD_ORDER,
    clean_domain_name,
    first_valid_names,
    parse_log_sections,
    parse_model_responses,
    published_query_logs,
)


DISPLAY_NAMES = {
    "Cosine": "Cosine",
    "MMR": "MMR",
    "GPT4o": "GPT-4o",
    "GPT4o-mini": "GPT-4o-mini",
    "GPT4": "GPT-4",
    "Llama 3.3 70B": "Llama 3.3 70B",
    "Llama 3.2 1B": "Llama 3.2 1B",
    "Llama 3.2 3B": "Llama 3.2 3B",
}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    ranking_rows: list[dict] = []
    cosine_rows: list[dict] = []
    validation_rows: list[dict] = []
    query_rows: list[dict] = []
    for query_number, path in enumerate(
        published_query_logs(ROOT / "historical_source" / "logs"), start=1
    ):
        query_id = f"Q{query_number}"
        sections = parse_log_sections(path.read_text(encoding="utf-8", errors="replace"))
        top_100 = [
            clean_domain_name(value)
            for value in sections["Top 100 Domains (Pre-MMR)"].splitlines()
            if clean_domain_name(value)
        ]
        allowed = set(top_100)
        mmr_30 = [
            clean_domain_name(value)
            for value in sections["Final 30 Domains (After MMR)"].splitlines()
            if clean_domain_name(value)
        ]
        responses = parse_model_responses(sections["Model Responses"])
        method_lists: dict[str, list[str]] = {
            "Cosine": top_100[:10],
            "MMR": mmr_30[:10],
        }
        for rank, name in enumerate(top_100[:100], start=1):
            cosine_rows.append(
                {
                    "query_id": query_id,
                    "condition": "Historical OpenAI complete cosine retrieval",
                    "rank": rank,
                    "domain_name": name,
                    "source_log": path.name,
                }
            )
        for historical_label, values in responses.items():
            valid = first_valid_names(values, allowed, 10)
            method_lists[historical_label] = valid
            validation_rows.append(
                {
                    "query_id": query_id,
                    "method": DISPLAY_NAMES.get(historical_label, historical_label),
                    "returned_lines": len(values),
                    "valid_unique_top100_names": len(first_valid_names(values, allowed, 100)),
                    "final_list_size": len(valid),
                    "all_final_names_in_top100": all(name in allowed for name in valid),
                }
            )
        for historical_label, values in method_lists.items():
            display = DISPLAY_NAMES.get(historical_label, historical_label)
            if len(values) != 10:
                raise RuntimeError(f"{query_id} {display} contains {len(values)} final names")
            for rank, name in enumerate(values, start=1):
                ranking_rows.append(
                    {
                        "query_id": query_id,
                        "method": display,
                        "rank": rank,
                        "domain_name": name,
                        "source_log": path.name,
                    }
                )
        query_rows.append(
            {
                "query_id": query_id,
                "original_query": " ".join(sections["Original Query"].split()),
                "expanded_query": " ".join(sections["Expanded Query"].split()),
                "source_log": path.name,
            }
        )

    rankings = pd.DataFrame(ranking_rows)
    expected_display = [DISPLAY_NAMES.get(method, method) for method in METHOD_ORDER]
    observed = rankings.groupby(["query_id", "method"]).size().unstack(fill_value=0)
    if set(observed.columns) != set(expected_display) or not (observed == 10).all().all():
        raise RuntimeError("Historical final lists do not form a complete 10 x 8 x 10 dataset")
    rankings.to_csv(RESULTS / "historical_final_recommendation_lists.csv", index=False)
    pd.DataFrame(cosine_rows).to_csv(
        RESULTS / "historical_complete_cosine_top100.csv", index=False
    )
    pd.DataFrame(validation_rows).to_csv(
        RESULTS / "historical_reranking_membership_validation.csv", index=False
    )
    pd.DataFrame(query_rows).to_csv(DATA / "historical_queries_from_logs.csv", index=False)
    summary = {
        "queries": int(rankings["query_id"].nunique()),
        "methods": expected_display,
        "final_names_per_query_method": 10,
        "all_eight_methods_retained": True,
        "expert_list_order": "randomized, as confirmed by the author; mapping supplied later",
    }
    (RESULTS / "historical_rankings_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Wrote all eight historical final recommendation lists")


if __name__ == "__main__":
    main()
