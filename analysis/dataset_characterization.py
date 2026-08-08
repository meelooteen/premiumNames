from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "historical_source"
RESULTS = ROOT / "revision1" / "results"


SCRIPT_PREFIXES = [
    "LATIN",
    "CYRILLIC",
    "GREEK",
    "ARABIC",
    "HEBREW",
    "DEVANAGARI",
    "BENGALI",
    "THAI",
    "HANGUL",
    "HIRAGANA",
    "KATAKANA",
    "CJK",
    "ARMENIAN",
    "GEORGIAN",
]


def script_set(value: str) -> tuple[str, ...]:
    found: set[str] = set()
    for char in value:
        if char.isascii() or char in ".-":
            continue
        name = unicodedata.name(char, "UNKNOWN")
        matched = next((prefix for prefix in SCRIPT_PREFIXES if name.startswith(prefix)), None)
        found.add(matched or "OTHER")
    return tuple(sorted(found)) or ("ASCII",)


def characterize(frame: pd.DataFrame, label: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    names = frame["domain"].astype(str).str.strip()
    lower = names.str.casefold()
    tld = lower.str.rsplit(".", n=1).str[-1]
    first_label = lower.str.split(".").str[0]
    labels = lower.str.count(r"\.") + 1
    full_length = names.str.len()
    first_length = first_label.str.len()
    non_ascii = names.map(lambda value: any(ord(char) > 127 for char in value))
    punycode = lower.str.contains("xn--", regex=False)
    scripts = names.map(script_set)
    script_counter = Counter("+".join(value) for value in scripts)

    summary = {
        "dataset": label,
        "rows": int(len(frame)),
        "unique_exact": int(names.nunique()),
        "duplicate_exact": int(names.duplicated().sum()),
        "unique_casefolded": int(lower.nunique()),
        "duplicate_casefolded": int(lower.duplicated().sum()),
        "missing_or_blank": int((names.eq("") | names.isna()).sum()),
        "unique_tlds": int(tld.nunique()),
        "ascii_only": int((~non_ascii).sum()),
        "contains_non_ascii": int(non_ascii.sum()),
        "literal_punycode": int(punycode.sum()),
        "label_count_mean": float(labels.mean()),
        "multi_label_beyond_tld": int((labels > 2).sum()),
        "full_name_length": {
            "min": int(full_length.min()),
            "mean": float(full_length.mean()),
            "median": float(full_length.median()),
            "p95": float(full_length.quantile(0.95)),
            "max": int(full_length.max()),
        },
        "first_label_length": {
            "min": int(first_length.min()),
            "mean": float(first_length.mean()),
            "median": float(first_length.median()),
            "p95": float(first_length.quantile(0.95)),
            "max": int(first_length.max()),
        },
        "unicode_script_combinations": dict(script_counter.most_common()),
    }
    tld_table = tld.value_counts().rename_axis("tld").reset_index(name="count")
    tld_table.insert(0, "dataset", label)
    tld_table["percent"] = tld_table["count"] / len(frame) * 100
    length_table = pd.DataFrame(
        {
            "dataset": label,
            "domain_name": names,
            "full_length": full_length,
            "first_label_length": first_length,
            "label_count": labels,
            "contains_non_ascii": non_ascii,
            "literal_punycode": punycode,
            "script_combination": scripts.map("+".join),
        }
    )
    return summary, tld_table, length_table


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    full = pd.read_csv(SOURCE / "domains_clean.csv")
    sample = pd.read_csv(SOURCE / "domains_sample.csv")
    full_summary, full_tlds, full_lengths = characterize(full, "full_697291")
    sample_summary, sample_tlds, sample_lengths = characterize(sample, "sample_30000")

    reproduced = full.sample(n=30_000, random_state=42)
    sampling = {
        "seed": 42,
        "sample_rows": len(sample),
        "same_order_as_pandas_seed_42_sample": bool(
            reproduced["domain"].astype(str).reset_index(drop=True).equals(
                sample["domain"].astype(str).reset_index(drop=True)
            )
        ),
        "same_set_as_pandas_seed_42_sample": set(reproduced["domain"].astype(str))
        == set(sample["domain"].astype(str)),
        "sample_is_subset_of_full": set(sample["domain"].astype(str)).issubset(
            set(full["domain"].astype(str))
        ),
    }
    payload = {
        "full_inventory": full_summary,
        "experimental_sample": sample_summary,
        "sampling_verification": sampling,
        "interpretation_note": (
            "Script labels are deterministic Unicode character categories, not inferred human languages."
        ),
    }
    (RESULTS / "dataset_characterization.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.concat([full_tlds, sample_tlds]).to_csv(RESULTS / "dataset_tld_distribution.csv", index=False)
    pd.concat([full_lengths, sample_lengths]).to_csv(
        RESULTS / "dataset_domain_name_characteristics.csv", index=False
    )
    print("Wrote dataset characterization outputs")


if __name__ == "__main__":
    main()
