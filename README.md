# NameGenie IEEE Access Revision Reproduction Package

This staging package contains only the code, de-identified data, prompts, settings, and derived results authorized for public release. Original development scripts, raw debug logs, credentials, questionnaire scans, and the 697,291-name marketplace inventory are not included.

## Current Scope

- The 30,000-name sample and generated descriptions are withheld until redistribution rights are confirmed; their checksums are recorded in private_artifact_hashes.json.
- Final candidate-level relevance judgments and retrieval metrics are included.
- The full marketplace inventory remains private. Its row count and SHA-256 checksum are provided so the source used for matching can be identified without redistribution.
- Expert and student files contain coded identifiers only.

## Licenses

Code is licensed under the MIT License in LICENSE-CODE.txt. Public data, prompt templates, settings, and documentation are licensed under Creative Commons Attribution 4.0 International as stated in LICENSE-DATA.md. Third-party source inventories are not relicensed by this package.

## Environment and Order

Create a Python 3.12 environment and install requirements.txt. Run pytest tests -q before reproducing analyses. The main analysis scripts are in analysis, shared functions are in src, and fixed settings are in config/revision_config.json. DATA_DICTIONARY.md documents every released CSV and JSON artifact. No API credential is needed to regenerate the released statistical tables from the retained rankings and final qrels. No credential belongs in a file.

This directory is a pre-release staging package. The final submission should cite an immutable tagged release at an exact commit.
