from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
RESULTS = REVISION / "results"
DATA = REVISION / "data"
sys.path.insert(0, str(REVISION / "src"))

from domain_name_recommender.core import (  # noqa: E402
    clean_domain_name,
    parse_log_sections,
    published_query_logs,
)


TOKEN_PATTERN = re.compile(r"(?u)\b\w+\b")


def tokenize_query(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_PATTERN.findall(text)]


def load_queries() -> pd.DataFrame:
    rows: list[dict] = []
    for query_number, path in enumerate(
        published_query_logs(ROOT / "historical_source" / "logs"), start=1
    ):
        sections = parse_log_sections(path.read_text(encoding="utf-8", errors="replace"))
        rows.append(
            {
                "query_id": f"Q{query_number}",
                "log_file": path.name,
                "original_query": " ".join(sections["Original Query"].split()),
                "expanded_query": " ".join(sections["Expanded Query"].split()),
                "historical_cosine_top_10": "; ".join(
                    clean_domain_name(value)
                    for value in sections["Top 100 Domains (Pre-MMR)"].splitlines()[:10]
                ),
            }
        )
    return pd.DataFrame(rows)


def load_expanded_documents(names: list[str]) -> tuple[list[str], list[str]]:
    archive_path = ROOT / "historical_source" / "retrieval_workflow.zip"
    documents_by_name: dict[str, str] = {}
    with ZipFile(archive_path) as archive:
        for entry in archive.namelist():
            if not entry.startswith("domains/") or not entry.endswith(".txt"):
                continue
            text = archive.read(entry).decode("utf-8", errors="replace")
            lines = text.splitlines()
            domain_name = entry[len("domains/") : -len(".txt")].casefold()
            # Match the historical indexing script, which embedded the first
            # domain-name line together with the generated description.
            documents_by_name[domain_name] = " ".join(lines)
    missing = [name for name in names if name.casefold() not in documents_by_name]
    documents = [documents_by_name.get(name.casefold(), name) for name in names]
    return documents, missing


def bm25_matrix(documents: list[str]) -> tuple[CountVectorizer, sparse.csc_matrix, np.ndarray, np.ndarray]:
    vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    counts = vectorizer.fit_transform(documents).tocsc()
    doc_lengths = np.asarray(counts.sum(axis=1)).ravel()
    average_length = float(doc_lengths.mean())
    document_frequency = np.diff(counts.indptr)
    n_documents = counts.shape[0]
    idf = np.log1p((n_documents - document_frequency + 0.5) / (document_frequency + 0.5))
    return vectorizer, counts, doc_lengths, idf


def bm25_scores(
    query: str,
    vectorizer: CountVectorizer,
    counts: sparse.csc_matrix,
    doc_lengths: np.ndarray,
    idf: np.ndarray,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    vocabulary = vectorizer.vocabulary_
    terms = Counter(tokenize_query(query))
    scores = np.zeros(counts.shape[0], dtype=np.float64)
    average_length = float(doc_lengths.mean())
    length_norm = k1 * (1 - b + b * doc_lengths / average_length)
    for token, query_frequency in terms.items():
        term_index = vocabulary.get(token)
        if term_index is None:
            continue
        column = counts.getcol(term_index).tocoo()
        frequencies = column.data
        contribution = idf[term_index] * frequencies * (k1 + 1) / (
            frequencies + length_norm[column.row]
        )
        scores[column.row] += contribution * query_frequency
    return scores


def top_indices(scores: np.ndarray, count: int) -> np.ndarray:
    count = min(count, len(scores))
    candidates = np.argpartition(-scores, count - 1)[:count]
    return candidates[np.argsort(-scores[candidates], kind="stable")]


def matrix_storage_bytes(
    counts: sparse.csc_matrix, lengths: np.ndarray, idf: np.ndarray
) -> int:
    return int(
        counts.data.nbytes
        + counts.indices.nbytes
        + counts.indptr.nbytes
        + lengths.nbytes
        + idf.nbytes
    )


def rank_condition(
    condition: str,
    query_text_column: str,
    queries: pd.DataFrame,
    names: list[str],
    vectorizer: CountVectorizer,
    counts: sparse.csc_matrix,
    lengths: np.ndarray,
    idf: np.ndarray,
) -> list[dict]:
    rows: list[dict] = []
    for _, query in queries.iterrows():
        scores = bm25_scores(query[query_text_column], vectorizer, counts, lengths, idf)
        indices = top_indices(scores, 200)
        for rank, index in enumerate(indices, start=1):
            rows.append(
                {
                    "query_id": query["query_id"],
                    "condition": condition,
                    "query_text": query[query_text_column],
                    "rank": rank,
                    "domain_name": names[int(index)],
                    "score": float(scores[int(index)]),
                }
            )
    return rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(ROOT / "historical_source" / "domains_sample.csv")
    names = sample["domain"].astype(str).tolist()
    queries = load_queries()
    queries.to_csv(DATA / "query_scenarios_original_and_expanded.csv", index=False)

    expanded_documents, missing = load_expanded_documents(names)
    expanded_build_start = time.perf_counter()
    expanded_vectorizer, expanded_counts, expanded_lengths, expanded_idf = bm25_matrix(expanded_documents)
    expanded_build_seconds = time.perf_counter() - expanded_build_start
    raw_documents = [re.sub(r"[.\-_]+", " ", value) for value in names]
    raw_build_start = time.perf_counter()
    raw_vectorizer, raw_counts, raw_lengths, raw_idf = bm25_matrix(raw_documents)
    raw_build_seconds = time.perf_counter() - raw_build_start

    expanded_search_start = time.perf_counter()
    rows = rank_condition(
        "BM25 expanded descriptions + original query",
        "original_query",
        queries,
        names,
        expanded_vectorizer,
        expanded_counts,
        expanded_lengths,
        expanded_idf,
    )
    expanded_search_seconds = time.perf_counter() - expanded_search_start
    raw_search_start = time.perf_counter()
    rows.extend(
        rank_condition(
            "BM25 raw domain names + original query",
            "original_query",
            queries,
            names,
            raw_vectorizer,
            raw_counts,
            raw_lengths,
            raw_idf,
        )
    )
    raw_search_seconds = time.perf_counter() - raw_search_start
    rankings = pd.DataFrame(rows)
    rankings.to_csv(RESULTS / "retrieval_bm25_rankings_top200.csv", index=False)

    overlap_rows: list[dict] = []
    for _, query in queries.iterrows():
        historical = set(str(query["historical_cosine_top_10"]).split("; "))
        for condition, group in rankings[rankings["query_id"].eq(query["query_id"])].groupby(
            "condition"
        ):
            bm25_top = set(group.nsmallest(10, "rank")["domain_name"])
            overlap_rows.append(
                {
                    "query_id": query["query_id"],
                    "condition": condition,
                    "top_10_overlap_with_historical_complete_cosine": len(historical & bm25_top),
                    "jaccard_top_10": len(historical & bm25_top) / len(historical | bm25_top),
                }
            )
    pd.DataFrame(overlap_rows).to_csv(RESULTS / "retrieval_bm25_top10_overlap.csv", index=False)
    summary = {
        "conditions": sorted(rankings["condition"].unique().tolist()),
        "queries": len(queries),
        "ranked_depth": 200,
        "bm25_parameters": {"k1": 1.5, "b": 0.75},
        "tokenization": "Unicode word tokens; punctuation and domain-name separators removed",
        "expanded_description_count": len(expanded_documents) - len(missing),
        "missing_expanded_descriptions": missing,
        "missing_description_fallback": "raw domain-name string used for the one missing description",
        "timing_seconds": {
            "expanded_description_index_build": expanded_build_seconds,
            "raw_name_index_build": raw_build_seconds,
            "expanded_description_ten_query_search": expanded_search_seconds,
            "raw_name_ten_query_search": raw_search_seconds,
        },
        "index_statistics": {
            "expanded_description_vocabulary": len(expanded_vectorizer.vocabulary_),
            "expanded_description_nonzero_term_counts": int(expanded_counts.nnz),
            "expanded_description_numeric_storage_bytes": matrix_storage_bytes(
                expanded_counts, expanded_lengths, expanded_idf
            ),
            "raw_name_vocabulary": len(raw_vectorizer.vocabulary_),
            "raw_name_nonzero_term_counts": int(raw_counts.nnz),
            "raw_name_numeric_storage_bytes": matrix_storage_bytes(
                raw_counts, raw_lengths, raw_idf
            ),
        },
    }
    (RESULTS / "retrieval_bm25_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Wrote local BM25 retrieval baselines")


if __name__ == "__main__":
    main()
