from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import faiss


PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data"
REPRODUCED = PACKAGE / "reproduced"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def membership_sha256(names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(names, key=str.casefold):
        digest.update(name.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def publication_key(label: str, domain_name: str) -> bytes:
    return hashlib.sha256(
        label.encode("ascii") + b"\0" + domain_name.encode("utf-8")
    ).digest()


def read_inventory(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["domain"]:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return [row["domain"] for row in reader]


def main() -> None:
    manifest_path = DATA / "source_materials_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample = read_inventory(DATA / "inventory_sample_30000.csv")
    full = read_inventory(DATA / "inventory_full_697291.csv")
    if len(sample) != 30_000 or len(set(sample)) != 30_000:
        raise ValueError("Experimental inventory count or uniqueness check failed")
    if len(full) != 697_291 or len(set(full)) != 697_291:
        raise ValueError("Full inventory count or uniqueness check failed")

    for inventory_name, names in [
        ("experimental_sample", sample),
        ("marketplace_scale", full),
    ]:
        record = manifest["inventories"][inventory_name]
        if membership_sha256(names) != record["membership_sha256"]:
            raise ValueError(f"Membership SHA-256 mismatch for {inventory_name}")
        order = record["public_row_order"]
        expected_order = sorted(
            names,
            key=lambda name: publication_key(order["label"], name),
        )
        if names != expected_order:
            raise ValueError(f"Public row-order verification failed for {inventory_name}")

    archive_path = DATA / "domain_name_descriptions_29999.zip"
    with ZipFile(archive_path) as archive:
        description_names = {
            Path(name).name[:-4]
            for name in archive.namelist()
            if name.startswith("domains/") and name.endswith(".txt")
        }
    missing = sorted(set(sample) - description_names)
    extra = sorted(description_names - set(sample))
    if len(description_names) != 29_999 or missing != ["0uz.com"] or extra:
        raise ValueError(
            f"Description archive mismatch: retained={len(description_names)}, "
            f"missing={missing}, extra={extra}"
        )

    metadata_path = DATA / "vectorstore" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_names = [entry["domain"] for entry in metadata]
    if len(metadata_names) != 30_000 or set(metadata_names) != set(sample):
        raise ValueError("Vector metadata does not match the 30,000-name inventory")

    index_path = DATA / "vectorstore" / "faiss_index_l2.index"
    index = faiss.read_index(str(index_path))
    if index.ntotal != 30_000:
        raise ValueError(f"Expected 30,000 vectors, found {index.ntotal}")

    checks = {
        "status": "passed",
        "experimental_inventory_rows": len(sample),
        "full_inventory_rows": len(full),
        "retained_description_files": len(description_names),
        "missing_description_files": missing,
        "vector_index_entries": int(index.ntotal),
        "vector_dimension": int(index.d),
        "public_inventory_row_order": "verified",
        "hash_checks": {},
    }
    declared_paths = [
        manifest["inventories"]["experimental_sample"],
        manifest["inventories"]["marketplace_scale"],
        manifest["descriptions"],
        manifest["vectorstore"]["index"],
        manifest["vectorstore"]["metadata"],
    ]
    for record in declared_paths:
        actual = sha256(PACKAGE / record["path"])
        if actual != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {record['path']}")
        checks["hash_checks"][record["path"]] = "passed"

    REPRODUCED.mkdir(parents=True, exist_ok=True)
    (REPRODUCED / "source_materials_verification.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
