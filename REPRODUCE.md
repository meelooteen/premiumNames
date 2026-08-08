# Reproducing the Released Results

The package verifies both released inventories, the retained description archive, the exact vector index, and its metadata, then regenerates the reported expert, student, generation-baseline, objective-diversity, and candidate-level retrieval tables without an API key.

## Windows PowerShell

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pytest tests -q
& .\.venv\Scripts\python.exe analysis\reproduce_release.py
```

## macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest tests -q
.venv/bin/python analysis/reproduce_release.py
```

The orchestrator writes regenerated files, `source_materials_verification.json`, and `reproduction_report.json` to `reproduced/`. It exits with an error if a source-material count or checksum fails, or if any required regenerated CSV differs from the frozen result beyond a numerical tolerance of `1e-10`.

## Scope

The release contains both fixed inventories, 29,999 retained generated descriptions, the exact 30,000-vector FAISS index and metadata, de-identified ratings, final relevance judgments, retained ranking outputs, generation responses and hit evidence, prompt and model settings, and analysis code. These materials support source-integrity checking and regeneration of the numerical tables reported in the revised manuscript.

The retained description corpus is missing the text file for `0uz.com`. The released FAISS index and metadata include its experimental vector and preserve the exact retrieval state used in the study. `data/source_materials_manifest.json` records this explicitly.

The two released inventory CSVs preserve exact membership but use deterministic publication-only row permutations. Row order is not an experimental variable and is not used by the reported analyses. `data/source_materials_manifest.json` records the ordering algorithm, public labels, file hashes, and order-independent membership hashes. The FAISS metadata remains the authoritative index-position mapping for the 30,000-name retrieval inventory.

## Optional API-Dependent Pipeline Run

To run the documented expansion, query embedding, vector retrieval, MMR, OpenAI reranking, and parsing path against the released index, set `OPENAI_API_KEY` in the process environment and run:

```powershell
& .\.venv\Scripts\python.exe analysis\run_retrieval_reranking.py --query "Your business or website description"
```

The reported model outputs are already frozen in the release. A new API run is a replication run, not a byte-for-byte regeneration of historical nondeterministic model responses.
