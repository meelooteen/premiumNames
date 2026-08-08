from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import faiss
import numpy as np
from openai import OpenAI


PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data"
EXPANSION_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-large"


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")
    return vector / norm


def expand_query(client: OpenAI, query: str) -> str:
    if len(query.split()) >= 100:
        return query
    prompt = (
        "Please expand the following query to approximately 150 words, preserving "
        "its original intent and adding relevant details, so we can use it better "
        f"in cosine similarity search:\n\n{query}"
    )
    response = client.chat.completions.create(
        model=EXPANSION_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=500,
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


def embed_query(client: OpenAI, query: str) -> np.ndarray:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=query)
    return normalize(np.asarray(response.data[0].embedding, dtype=np.float32))


def mmr_indices(
    vectors: np.ndarray,
    query_vector: np.ndarray,
    count: int,
    lambda_value: float,
) -> list[int]:
    vectors = np.vstack([normalize(vector) for vector in vectors])
    relevance = vectors @ query_vector
    selected: list[int] = []
    candidates = list(range(len(vectors)))
    while candidates and len(selected) < count:
        scores = []
        for candidate in candidates:
            redundancy = (
                max(float(vectors[candidate] @ vectors[item]) for item in selected)
                if selected
                else 0.0
            )
            scores.append(
                lambda_value * float(relevance[candidate])
                - (1.0 - lambda_value) * redundancy
            )
        winner = candidates[int(np.argmax(scores))]
        selected.append(winner)
        candidates.remove(winner)
    return selected


def reranking_prompt(candidate_names: list[str], query: str) -> str:
    body = "\n".join(candidate_names)
    return (
        f"From the following list of {len(candidate_names)} domain names, select the "
        f"15 best ones based on relevance to the user query:\n\n{body}\n"
        "----- Return nothing but the list of domain names. No introduction and no "
        "explanation. List exactly 15 domain names. Do not generate domain names that "
        f"are not in the list. ----- USER QUERY:\n{query}"
    )


def parse_reranking_output(text: str, candidates: list[str]) -> list[str]:
    lookup = {name.casefold(): name for name in candidates}
    selected: list[str] = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        cleaned = cleaned.strip("`\"' ")
        canonical = lookup.get(cleaned.casefold())
        if canonical is not None and canonical not in selected:
            selected.append(canonical)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the documented domain name retrieval and OpenAI reranking path."
    )
    parser.add_argument("--query", required=True)
    parser.add_argument("--reranker", default="gpt-4o-mini")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--final-k", type=int, default=10)
    parser.add_argument("--mmr-lambda", type=float, default=0.7)
    parser.add_argument("--output", type=Path, default=Path("retrieval_output.json"))
    args = parser.parse_args()

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    client = OpenAI(api_key=key)
    prepared_query = expand_query(client, args.query)
    query_vector = embed_query(client, prepared_query)

    index = faiss.read_index(str(DATA / "vectorstore" / "faiss_index_l2.index"))
    metadata = json.loads(
        (DATA / "vectorstore" / "metadata.json").read_text(encoding="utf-8")
    )
    scores, absolute_indices = index.search(query_vector[None, :], args.top_k)
    absolute = absolute_indices[0].tolist()
    candidate_names = [metadata[index_value]["domain"] for index_value in absolute]
    candidate_vectors = np.vstack([index.reconstruct(index_value) for index_value in absolute])

    mmr_relative = mmr_indices(
        candidate_vectors, query_vector, args.final_k, args.mmr_lambda
    )
    mmr_names = [candidate_names[index_value] for index_value in mmr_relative]

    response = client.chat.completions.create(
        model=args.reranker,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": reranking_prompt(candidate_names, prepared_query)},
        ],
        max_tokens=150,
        temperature=0.5,
    )
    raw_reranking_output = response.choices[0].message.content.strip()
    valid_reranked = parse_reranking_output(raw_reranking_output, candidate_names)

    result = {
        "original_query": args.query,
        "prepared_query": prepared_query,
        "models": {
            "query_expansion": EXPANSION_MODEL,
            "embedding": EMBEDDING_MODEL,
            "reranker": args.reranker,
        },
        "parameters": {
            "top_k": args.top_k,
            "final_k": args.final_k,
            "mmr_lambda": args.mmr_lambda,
        },
        "cosine_top_10": candidate_names[: args.final_k],
        "mmr_top_10": mmr_names,
        "reranker_raw_output": raw_reranking_output,
        "reranker_valid_candidates": valid_reranked,
        "reranker_top_10": valid_reranked[: args.final_k],
        "cosine_scores": scores[0].astype(float).tolist(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
