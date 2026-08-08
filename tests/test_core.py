from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


REVISION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REVISION / "src"))

from domain_name_recommender.core import (  # noqa: E402
    clean_domain_name,
    first_valid_names,
    mmr_indices,
    normalize_rows,
    parse_log_sections,
    parse_model_responses,
    top_k_indices,
)


def test_clean_domain_name_removes_list_markers() -> None:
    assert clean_domain_name(" 12. Example.COM ") == "example.com"
    assert clean_domain_name("- `Other.ai`") == "other.ai"


def test_first_valid_names_enforces_membership_and_uniqueness() -> None:
    values = ["1. a.com", "invented.com", "a.com", "b.com", "c.com"]
    assert first_valid_names(values, {"a.com", "b.com", "c.com"}, 3) == [
        "a.com",
        "b.com",
        "c.com",
    ]


def test_parse_sections_and_model_responses() -> None:
    text = "========== Original Query ==========\nhello\n========== Model Responses ==========\n--- GPT-4 ---\n1. a.com\n"
    sections = parse_log_sections(text)
    assert sections["Original Query"] == "hello"
    assert parse_model_responses(sections["Model Responses"])["GPT-4"] == ["a.com"]


def test_normalize_rows_rejects_zero_vector() -> None:
    with pytest.raises(ValueError):
        normalize_rows(np.array([[0.0, 0.0]], dtype=np.float32))


def test_normalize_rows_produces_unit_vectors() -> None:
    normalized = normalize_rows(np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32))
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), [1.0, 1.0])


def test_top_k_indices_returns_descending_scores() -> None:
    scores = np.array([0.2, 0.9, 0.4, 0.7], dtype=np.float32)
    assert top_k_indices(scores, 3).tolist() == [1, 3, 2]


def test_top_k_indices_rejects_invalid_count() -> None:
    with pytest.raises(ValueError):
        top_k_indices(np.array([1.0]), 0)


def test_mmr_lambda_one_matches_relevance_order() -> None:
    vectors = np.array([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]], dtype=np.float32)
    assert mmr_indices(vectors, np.array([1.0, 0.0]), 1.0, 3) == [0, 1, 2]


def test_mmr_output_has_requested_unique_indices() -> None:
    vectors = np.eye(4, dtype=np.float32)
    selected = mmr_indices(vectors, np.ones(4, dtype=np.float32), 0.5, 3)
    assert len(selected) == 3
    assert len(set(selected)) == 3
    assert all(0 <= value < 4 for value in selected)


def test_seeded_sampling_is_deterministic() -> None:
    population = np.arange(100)
    first = np.random.default_rng(42).choice(population, size=20, replace=False)
    second = np.random.default_rng(42).choice(population, size=20, replace=False)
    assert first.tolist() == second.tolist()
