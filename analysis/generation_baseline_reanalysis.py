from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tiktoken


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RELEASE_MODE = (PACKAGE_ROOT / ".release-package").exists()
if RELEASE_MODE:
    ROOT = PACKAGE_ROOT
    SOURCE = ROOT / "data"
    DATA = ROOT / "data"
    RESULTS = ROOT / "reproduced"
else:
    ROOT = Path(__file__).resolve().parents[2]
    SOURCE = ROOT / "generation_filter_experiment"
    DATA = ROOT / "revision1" / "data"
    RESULTS = ROOT / "revision1" / "results"
ENCODING = tiktoken.get_encoding("o200k_base")
EMBEDDING_ENCODING = tiktoken.get_encoding("cl100k_base")
INPUT_PRICE = 0.15
OUTPUT_PRICE = 0.60
EMBEDDING_PRICE = 0.13
GPT4O_MINI_RERANKING_COST = 0.00073155
SYSTEM_PROMPT = (
    "You generate candidate domain names for a domain name search task. "
    "Return only domain names, one per line. Do not include explanations."
)


def make_prompt(query: str, batch_size: int) -> str:
    return f"""
Generate {batch_size} plausible premium domain name candidates for this business or website description.

Description:
{query}

Rules:
- Return exactly {batch_size} domain names.
- One domain name per line.
- Include a TLD for every name.
- Do not number the lines.
- Do not explain the choices.
- Do not check availability.
- Generate names as if using the common generation-then-filter approach.
""".strip()


def split_names(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip().lower() for part in str(value).split(";") if part.strip()]


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    phat = successes / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denominator
    return centre - margin, centre + margin


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(SOURCE / "generation_filter_raw_responses.csv")
    runs = pd.read_csv(SOURCE / "generation_filter_full_inventory_runs.csv")
    hits = pd.read_csv(SOURCE / "generation_filter_hit_evidence.csv")

    all_candidate_occurrences: list[str] = []
    input_content_tokens = 0
    output_tokens = 0
    output_characters = 0
    for _, row in raw.iterrows():
        parsed = split_names(row["parsed_domains"])
        all_candidate_occurrences.extend(parsed)
        prompt = make_prompt(str(row["generation_filter_test_query"]), 500)
        input_content_tokens += len(ENCODING.encode(SYSTEM_PROMPT)) + len(ENCODING.encode(prompt))
        response = str(row["raw_response"])
        output_tokens += len(ENCODING.encode(response))
        output_characters += len(response)

    run_level_unique_occurrences = int(runs["generated_unique"].sum())
    global_unique_names = len(set(all_candidate_occurrences))
    requested = int(runs["batch_size_requested"].sum()) if "batch_size_requested" in runs else 100_000
    # ChatML overhead is not preserved by the API. Keep the content total and a
    # documented estimate of nine overhead tokens per two-message request separate.
    estimated_overhead = len(raw) * 9
    estimated_input_tokens = input_content_tokens + estimated_overhead
    reconstructed_cost = estimated_input_tokens / 1e6 * INPUT_PRICE + output_tokens / 1e6 * OUTPUT_PRICE
    cost_per_run_level_unique = reconstructed_cost / run_level_unique_occurrences

    queries = pd.read_csv(
        DATA / "query_scenarios_original_and_expanded.csv"
    )
    query_expansion_input_tokens = []
    query_expansion_output_tokens = []
    query_embedding_tokens = []
    for row in queries.itertuples(index=False):
        prompt = (
            "Please expand the following query to approximately 150 words, "
            "preserving its original intent and adding relevant details, so we can use "
            f"it better in cosine similarity search:\n\n{row.original_query}"
        )
        query_expansion_input_tokens.append(
            len(ENCODING.encode("You are a helpful assistant."))
            + len(ENCODING.encode(prompt))
            + 9
        )
        query_expansion_output_tokens.append(
            len(ENCODING.encode(str(row.expanded_query)))
        )
        query_embedding_tokens.append(
            len(EMBEDDING_ENCODING.encode(str(row.expanded_query)))
        )
    mean_query_expansion_cost = float(
        np.mean(query_expansion_input_tokens) / 1e6 * INPUT_PRICE
        + np.mean(query_expansion_output_tokens) / 1e6 * OUTPUT_PRICE
    )
    mean_query_embedding_cost = float(
        np.mean(query_embedding_tokens) / 1e6 * EMBEDDING_PRICE
    )
    complete_search_cost = (
        mean_query_expansion_cost
        + mean_query_embedding_cost
        + GPT4O_MINI_RERANKING_COST
    )

    inventory_rows: list[dict] = []
    for inventory, successes in [("sample_30000", 7), ("full_697291", 272)]:
        rate = successes / run_level_unique_occurrences
        low, high = wilson(successes, run_level_unique_occurrences)
        expected = 10 / rate
        expected_low = 10 / high
        expected_high = 10 / low
        expected_cost = expected * cost_per_run_level_unique
        cost_low = expected_low * cost_per_run_level_unique
        cost_high = expected_high * cost_per_run_level_unique
        inventory_rows.append(
            {
                "inventory": inventory,
                "denominator_run_level_unique_candidate_occurrences": run_level_unique_occurrences,
                "hit_occurrences": successes,
                "observed_hit_probability": rate,
                "wilson_95_probability_low": low,
                "wilson_95_probability_high": high,
                "expected_candidates_for_10_hits": expected,
                "expected_candidates_95_low": expected_low,
                "expected_candidates_95_high": expected_high,
                "estimated_cost_for_10_hits_usd": expected_cost,
                "estimated_cost_95_low_usd": cost_low,
                "estimated_cost_95_high_usd": cost_high,
                "cost_multiple_vs_complete_gpt4o_mini_search": expected_cost / complete_search_cost,
                "cost_multiple_95_low": cost_low / complete_search_cost,
                "cost_multiple_95_high": cost_high / complete_search_cost,
            }
        )
    inventory_table = pd.DataFrame(inventory_rows)
    inventory_table.to_csv(RESULTS / "generation_baseline_cost_and_probability.csv", index=False)

    hits_out = hits.rename(columns={"hit_domain_name": "matched_domain_name"}).copy()
    hits_out["evidence_scope"] = "preserved generation response matched against fixed inventory"
    hits_out.to_csv(RESULTS / "generation_baseline_hit_evidence.csv", index=False)

    flow = pd.DataFrame(
        [
            ("API calls", len(raw)),
            ("Candidates requested", requested),
            ("Run-level unique parseable candidate occurrences", run_level_unique_occurrences),
            ("Globally unique parseable domain names", global_unique_names),
            ("Repeated run-level candidate occurrences", run_level_unique_occurrences - global_unique_names),
            ("30,000-inventory hit occurrences", 7),
            ("697,291-inventory hit occurrences", 272),
            ("Unique 30,000-inventory matched names", hits_out.loc[hits_out["inventory"].eq("paper_30k"), "matched_domain_name"].nunique()),
            ("Unique 697,291-inventory matched names", hits_out.loc[hits_out["inventory"].eq("full_697k"), "matched_domain_name"].nunique()),
        ],
        columns=["stage", "count"],
    )
    flow.to_csv(RESULTS / "generation_baseline_candidate_flow.csv", index=False)

    summary = {
        "api_calls": len(raw),
        "queries": int(raw["query_id"].nunique()),
        "runs_per_query": int(raw.groupby("query_id").size().mode().iloc[0]),
        "requested_candidates": requested,
        "run_level_unique_parseable_candidate_occurrences": run_level_unique_occurrences,
        "globally_unique_parseable_domain_names": global_unique_names,
        "denominator_definition": (
            "The hit-rate denominator is the sum of names made unique within each API response. "
            "The same name generated in two different calls contributes two candidate occurrences."
        ),
        "token_accounting": {
            "saved_api_usage_objects": False,
            "input_content_tokens": input_content_tokens,
            "estimated_chat_message_overhead_tokens": estimated_overhead,
            "estimated_total_input_tokens": estimated_input_tokens,
            "output_tokens": output_tokens,
            "output_characters": output_characters,
            "pricing_usd_per_million": {"input": INPUT_PRICE, "output": OUTPUT_PRICE},
            "reconstructed_total_cost_usd": reconstructed_cost,
            "cost_per_run_level_unique_candidate_occurrence_usd": cost_per_run_level_unique,
        },
        "complete_gpt_4o_mini_search_cost": {
            "mean_query_expansion_input_tokens": float(
                np.mean(query_expansion_input_tokens)
            ),
            "mean_query_expansion_output_tokens": float(
                np.mean(query_expansion_output_tokens)
            ),
            "mean_query_expansion_cost_usd": mean_query_expansion_cost,
            "mean_query_embedding_tokens": float(np.mean(query_embedding_tokens)),
            "mean_query_embedding_cost_usd": mean_query_embedding_cost,
            "gpt_4o_mini_reranking_cost_usd": GPT4O_MINI_RERANKING_COST,
            "total_cost_per_search_usd": complete_search_cost,
        },
        "wording_requirement": (
            "Use 'run-level unique parseable candidate occurrences', not '76,260 globally unique names'. "
            "Describe token totals as reconstructed from preserved prompts and outputs."
        ),
    }
    (RESULTS / "generation_baseline_reanalysis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Wrote generation-baseline reanalysis")


if __name__ == "__main__":
    main()
