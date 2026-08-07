# Reproducing the Released Results

The package regenerates the reported expert, student, generation-baseline, objective-diversity, and candidate-level retrieval tables without an API key and without either withheld source inventory.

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

The orchestrator writes regenerated files and `reproduction_report.json` to `reproduced/`. It exits with an error if any required regenerated CSV differs from the frozen result beyond a numerical tolerance of `1e-10`.

## Scope

The release contains de-identified ratings, final relevance judgments, retained ranking outputs, generation responses and hit evidence, prompt and model settings, and analysis code. These are sufficient to regenerate the numerical tables reported in the revised manuscript.

The 697,291-name marketplace inventory, questionnaire scans, credentials, and original development workspace are withheld. Scripts that require those private sources are included only where useful for methodological transparency; rerunning the original indexing or API-generation stages is not required to verify the reported results. Checksums identify the withheld inventories used in the study.
