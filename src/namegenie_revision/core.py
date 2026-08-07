from __future__ import annotations

import re
from pathlib import Path

import numpy as np


METHOD_ORDER = [
    "Cosine",
    "MMR",
    "GPT-4o",
    "GPT-4o-mini",
    "GPT-4",
    "Llama 3.3 70B",
    "Llama 3.2 1B",
    "Llama 3.2 3B",
]


def parse_log_sections(text: str) -> dict[str, str]:
    markers = list(re.finditer(r"^=+\s*(.*?)\s*=+\s*$", text, re.MULTILINE))
    sections: dict[str, str] = {}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        sections[marker.group(1).strip()] = text[marker.end() : end].strip()
    return sections


def clean_domain_name(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", value)
    value = value.strip().strip("`").strip('"').strip("'")
    return value.strip().lower().rstrip(".,;:")


def parse_model_responses(text: str) -> dict[str, list[str]]:
    responses: dict[str, list[str]] = {}
    markers = list(re.finditer(r"^---\s*(.*?)\s*---\s*$", text, re.MULTILINE))
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        responses[marker.group(1).strip()] = [
            clean_domain_name(line)
            for line in text[marker.end() : end].splitlines()
            if clean_domain_name(line)
        ]
    return responses


def first_valid_names(values: list[str], allowed: set[str], count: int = 10) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    for value in values:
        name = clean_domain_name(value)
        if name in allowed and name not in seen:
            selected.append(name)
            seen.add(name)
        if len(selected) == count:
            break
    return selected


def published_query_logs(log_folder: Path, expected: int = 10) -> list[Path]:
    selected: list[Path] = []
    seen_queries: set[str] = set()
    for path in sorted(log_folder.glob("*_retrieval_output.txt")):
        sections = parse_log_sections(path.read_text(encoding="utf-8", errors="replace"))
        query = " ".join(sections.get("Original Query", "").split())
        if not query or query in seen_queries:
            continue
        selected.append(path)
        seen_queries.add(query)
        if len(selected) == expected:
            break
    if len(selected) != expected:
        raise RuntimeError(f"Expected {expected} unique query logs, found {len(selected)}")
    return selected


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero vector")
    return vectors / norms


def top_k_indices(scores: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(scores)
    if values.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if count < 1 or count > len(values):
        raise ValueError("count must be between 1 and the number of scores")
    candidates = np.argpartition(-values, count - 1)[:count]
    return candidates[np.argsort(-values[candidates], kind="stable")]


def mmr_indices(
    candidate_vectors: np.ndarray,
    query_vector: np.ndarray,
    lambda_value: float,
    count: int = 10,
) -> list[int]:
    if not 0.0 <= lambda_value <= 1.0:
        raise ValueError("lambda_value must be between 0 and 1")
    vectors = normalize_rows(candidate_vectors)
    query = np.asarray(query_vector, dtype=np.float32)
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        raise ValueError("Cannot use a zero query vector")
    query = query / query_norm
    relevance = vectors @ query
    selected: list[int] = []
    candidates = list(range(len(vectors)))
    while candidates and len(selected) < min(count, len(vectors)):
        scores: list[float] = []
        for candidate in candidates:
            redundancy = 0.0
            if selected:
                redundancy = float(np.max(vectors[selected] @ vectors[candidate]))
            scores.append(lambda_value * float(relevance[candidate]) - (1 - lambda_value) * redundancy)
        best_offset = int(np.argmax(scores))
        selected.append(candidates.pop(best_offset))
    return selected
