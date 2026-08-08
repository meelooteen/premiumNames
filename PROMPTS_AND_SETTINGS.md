# Prompt Templates and Model Settings

This file records the prompt templates and model settings used by the retained
experimental domain name recommender pipeline. Placeholders in braces were replaced at run
time. API credentials are not part of the replication material.

## Domain Name Description Generation

Model: `gpt-4o-mini`

System message:

```text
You are a helpful assistant creating creative and unique descriptions for domain names. Always reply with just the description, no introductions, recaps, or extra sentences.
```

User message:

```text
Generate a 400-word description for this domain name. These descriptions will be used in RAGs for domain name suggestion tools; be creative and mention various ways people could use this domain. Domain: {domain_name}
```

The batch request used `max_tokens = 1500`. No explicit temperature was stored
in the request, so the provider default applied.

## Query Expansion

Model: `gpt-4o-mini`

System message:

```text
You are a helpful assistant.
```

User message:

```text
Please expand the following query to approximately 150 words, preserving its original intent and adding relevant details, so we can use it better in cosine similarity search:

{original_query}
```

Settings: `max_tokens = 500`, `temperature = 0.7`. Queries below 100 words
were expanded; longer queries were used without expansion.

## LLM Reranking

OpenAI models: `gpt-4o`, `gpt-4o-mini`, and `gpt-4`.

Llama models: `llama3.3-70b`, `llama3.2-1b`, and `llama3.2-3b`, using the
model identifiers recorded by the historical provider integration.

OpenAI system message:

```text
You are a helpful assistant.
```

User message:

```text
From the following list of {len(domains_argument)} domains, select the 15 best ones based on relevance to the user query:

{retrieved_domain_names, one per line}

----- Return nothing but the list of domain names. No "here is", no explanation, just the list. List exactly 15 domains. No more, no less. No hallucinating domains that are not in the list. You get 100 domains, you return exactly 15 of them. -------- USER QUERY:
{prepared_user_query}
```

The braces above identify run-time substitutions; the quoted use of `domains`
is preserved because it is part of the historical prompt text. The retained
implementation supplied the 100 retrieved names in the list body.

Settings: `temperature = 0.5`; the OpenAI request used `max_tokens = 150`, and
the Llama request used `max_length = 150`, `top_p = 1.0`, and
`frequency_penalty = 0.0`.

Responses were parsed as nonempty lines. The prompt requested 15 candidates to
leave a buffer for parsing and validation. The evaluated recommendation list
used the first 10 valid returned domain names.

## Embeddings and Retrieval

- Embedding model: `text-embedding-3-large`.
- Stored vectors and query vectors were L2-normalized so inner product represented
  cosine similarity.
- First-stage retrieval depth in the historical evaluation: 100.
- Final recommendation-list size: 10.
- Historical MMR setting: `lambda = 0.7`.
