from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from fastembed import TextEmbedding


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "revision1"
RESULTS = REVISION / "results"
DATA = REVISION / "data"
CACHE = REVISION / "cache" / "fastembed"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
sys.path.insert(0, str(REVISION / "src"))

from domain_name_recommender.core import mmr_indices, normalize_rows  # noqa: E402


def load_documents(names: list[str]) -> tuple[list[str], list[str]]:
    descriptions: dict[str, str] = {}
    with ZipFile(ROOT / "historical_source" / "retrieval_workflow.zip") as archive:
        for entry in archive.namelist():
            if entry.startswith("domains/") and entry.endswith(".txt"):
                text = archive.read(entry).decode("utf-8", errors="replace")
                lines = text.splitlines()
                name = entry[len("domains/") : -len(".txt")].casefold()
                # Match the complete historical input: domain-name line plus
                # generated description.
                descriptions[name] = " ".join(lines)
    missing = [name for name in names if name.casefold() not in descriptions]
    return [descriptions.get(name.casefold(), name) for name in names], missing


def objective_diversity(vectors: np.ndarray) -> float:
    normalized = normalize_rows(vectors).astype(np.float64)
    similarities = normalized @ normalized.T
    pairwise = similarities[np.triu_indices(len(normalized), 1)]
    return float(np.mean(1 - pairwise))


def top_indices(scores: np.ndarray, count: int) -> np.ndarray:
    candidates = np.argpartition(-scores, count - 1)[:count]
    return candidates[np.argsort(-scores[candidates], kind="stable")]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    names = pd.read_csv(ROOT / "historical_source" / "domains_sample.csv")["domain"].astype(str).tolist()
    queries = pd.read_csv(DATA / "query_scenarios_original_and_expanded.csv")
    documents, missing = load_documents(names)

    model_start = time.perf_counter()
    model = TextEmbedding(model_name=MODEL_NAME, cache_dir=str(CACHE), threads=8)
    model_load_seconds = time.perf_counter() - model_start

    vector_path = DATA / "bge_small_en_v1_5_domain_name_plus_description_vectors.npy"
    if vector_path.exists():
        document_vectors = np.load(vector_path)
        document_embedding_seconds = None
        vector_source = "loaded cached revision vector file"
    else:
        embed_start = time.perf_counter()
        document_vectors = np.vstack(list(model.embed(documents, batch_size=128))).astype(np.float32)
        document_embedding_seconds = time.perf_counter() - embed_start
        np.save(vector_path, document_vectors)
        vector_source = "new local open-source embeddings"
    document_vectors = normalize_rows(document_vectors)

    raw_vector_path = DATA / "bge_small_en_v1_5_raw_domain_name_vectors.npy"
    if raw_vector_path.exists():
        raw_name_vectors = np.load(raw_vector_path)
        raw_name_embedding_seconds = None
        raw_vector_source = "loaded cached revision vector file"
    else:
        raw_start = time.perf_counter()
        raw_name_vectors = np.vstack(list(model.embed(names, batch_size=256))).astype(np.float32)
        raw_name_embedding_seconds = time.perf_counter() - raw_start
        np.save(raw_vector_path, raw_name_vectors)
        raw_vector_source = "new local open-source embeddings"
    raw_name_vectors = normalize_rows(raw_name_vectors)

    query_start = time.perf_counter()
    original_query_vectors = np.vstack(
        list(model.query_embed(queries["original_query"].astype(str).tolist()))
    ).astype(np.float32)
    expanded_query_vectors = np.vstack(
        list(model.query_embed(queries["expanded_query"].astype(str).tolist()))
    ).astype(np.float32)
    query_embedding_seconds = time.perf_counter() - query_start
    original_query_vectors = normalize_rows(original_query_vectors)
    expanded_query_vectors = normalize_rows(expanded_query_vectors)
    np.save(DATA / "bge_small_en_v1_5_original_query_vectors.npy", original_query_vectors)
    np.save(DATA / "bge_small_en_v1_5_expanded_query_vectors.npy", expanded_query_vectors)

    ranking_rows: list[dict] = []
    sensitivity_rows: list[dict] = []
    depths = [50, 100, 200]
    lambdas = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
    search_start = time.perf_counter()
    conditions = [
        (
            "BGE raw domain names + original query",
            raw_name_vectors,
            original_query_vectors,
        ),
        (
            "BGE raw domain names + expanded query",
            raw_name_vectors,
            expanded_query_vectors,
        ),
        (
            "BGE expanded descriptions + original query",
            document_vectors,
            original_query_vectors,
        ),
        (
            "BGE expanded descriptions + expanded query",
            document_vectors,
            expanded_query_vectors,
        ),
    ]
    for query_index, query in queries.iterrows():
        for condition_name, condition_documents, condition_queries in conditions:
            condition_scores = condition_documents @ condition_queries[query_index]
            condition_ranked_200 = top_indices(condition_scores, 200)
            for rank, document_index in enumerate(condition_ranked_200, start=1):
                ranking_rows.append(
                    {
                        "query_id": query["query_id"],
                        "condition": condition_name,
                        "rank": rank,
                        "domain_name": names[int(document_index)],
                        "cosine_similarity": float(condition_scores[int(document_index)]),
                    }
                )

        scores = document_vectors @ expanded_query_vectors[query_index]
        ranked_200 = top_indices(scores, 200)
        for depth in depths:
            candidates = ranked_200[:depth]
            direct = candidates[:10]
            sensitivity_rows.append(
                {
                    "query_id": query["query_id"],
                    "candidate_depth": depth,
                    "method": "direct cosine",
                    "lambda": np.nan,
                    "top_10": "; ".join(names[int(index)] for index in direct),
                    "mean_query_similarity": float(scores[direct].mean()),
                    "objective_intra_list_diversity": objective_diversity(document_vectors[direct]),
                }
            )
            for lambda_value in lambdas:
                relative = mmr_indices(
                    document_vectors[candidates],
                    expanded_query_vectors[query_index],
                    lambda_value,
                    10,
                )
                selected = candidates[np.asarray(relative)]
                sensitivity_rows.append(
                    {
                        "query_id": query["query_id"],
                        "candidate_depth": depth,
                        "method": "MMR",
                        "lambda": lambda_value,
                        "top_10": "; ".join(names[int(index)] for index in selected),
                        "mean_query_similarity": float(scores[selected].mean()),
                        "objective_intra_list_diversity": objective_diversity(
                            document_vectors[selected]
                        ),
                    }
                )
    search_seconds = time.perf_counter() - search_start
    pd.DataFrame(ranking_rows).to_csv(
        RESULTS / "retrieval_bge_open_source_rankings_top200.csv", index=False
    )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(RESULTS / "retrieval_bge_depth_lambda_sensitivity.csv", index=False)
    summary = (
        sensitivity.groupby(["candidate_depth", "method", "lambda"], dropna=False)
        .agg(
            queries=("query_id", "nunique"),
            mean_query_similarity=("mean_query_similarity", "mean"),
            sd_query_similarity=("mean_query_similarity", "std"),
            mean_objective_diversity=("objective_intra_list_diversity", "mean"),
            sd_objective_diversity=("objective_intra_list_diversity", "std"),
        )
        .reset_index()
    )
    summary.to_csv(RESULTS / "retrieval_bge_depth_lambda_summary.csv", index=False)

    metadata = {
        "model": MODEL_NAME,
        "library": "fastembed 0.4.2",
        "documents": len(documents),
        "queries": len(queries),
        "vector_dimensions": int(document_vectors.shape[1]),
        "missing_descriptions": missing,
        "missing_description_fallback": "raw domain-name string",
        "query_instruction": "FastEmbed query_embed model-specific query processing",
        "document_truncation": "model default maximum token length; longer descriptions are truncated",
        "vector_source": vector_source,
        "model_load_seconds": model_load_seconds,
        "document_embedding_seconds": document_embedding_seconds,
        "raw_name_vector_source": raw_vector_source,
        "raw_name_embedding_seconds": raw_name_embedding_seconds,
        "query_embedding_seconds": query_embedding_seconds,
        "search_and_sensitivity_seconds": search_seconds,
        "paid_api_cost_usd": 0,
    }
    (RESULTS / "retrieval_bge_open_source_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("Wrote open-source embedding baseline and sensitivity results")


if __name__ == "__main__":
    main()
