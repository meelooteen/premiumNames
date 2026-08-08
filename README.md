# NameGenie IEEE Access Revision Reproduction Package

This package contains the code, de-identified data, prompts, settings, source materials, a redacted blank historical expert evaluation form, the historical student instructions, and derived results needed to verify the revised study and rerun its documented retrieval pipeline. Credentials, completed questionnaire scans, direct participant identifiers, raw debug logs, and unrelated development code are excluded.

## Released Scope

- The exact 30,000-name experimental inventory and 697,291-name marketplace-scale inventory are in `data/` as one-column CSV files. Their public CSV row orders are deterministic publication-only permutations; membership is unchanged, and no reported analysis uses CSV row position as data. The FAISS metadata retains the index-to-domain mapping used for retrieval.
- The 29,999 retained generated domain-name descriptions are in `data/domain_name_descriptions_29999.zip`.
- The exact experimental FAISS index and its 30,000-entry metadata file are in `data/vectorstore/`. The index includes the vector for `0uz.com`; its generated description text file is the single item absent from the retained text corpus.
- Final candidate-level relevance judgments, historical rankings, recommendation lists, generation responses, hit evidence, and retrieval metrics are included.
- Expert and student files contain coded identifiers only.
- The redacted blank historical expert evaluation form, including its instructions and 11 query sheets, and a verbatim text-only transcription of the historical student instructions are in `documentation/`. Completed questionnaires and their scans are not included.
- `analysis/run_retrieval_reranking.py` is a credential-free source file that reads API credentials only from the process environment and implements the documented expansion, vector retrieval, MMR, reranking, and output-parsing path.

## Licenses

Code is licensed under the MIT License in `LICENSE-CODE.txt`. Released data, source inventories, generated descriptions, prompt templates, settings, and documentation are licensed under Creative Commons Attribution 4.0 International as stated in `LICENSE-DATA.md`.

## Environment and Order

Create a Python 3.12 environment and install `requirements.txt`. Run `pytest tests -q` before reproducing analyses. The main analysis scripts are in `analysis/`, shared functions are in `src/`, and fixed settings are in `config/revision_config.json`. `DATA_DICTIONARY.md` documents the released data and result artifacts. No API credential is needed to verify source-material integrity or regenerate the released statistical tables from the retained rankings and final relevance judgments. No credential belongs in a file.
