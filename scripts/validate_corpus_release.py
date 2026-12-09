"""Validate that a filtered corpus manifest is complete enough for a frozen release."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_release(manifest: dict[str, Any], split_dir: Path) -> list[str]:
    errors: list[str] = []
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict) or not dataset.get("id") or not dataset.get("version"):
        errors.append("dataset.id and dataset.version are required")

    inputs = manifest.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        errors.append("manifest.inputs must contain at least one source")
    else:
        for index, source in enumerate(inputs):
            if not isinstance(source, dict):
                errors.append(f"inputs[{index}] must be an object")
                continue
            prefix = f"inputs[{index}]"
            required = ("source_id", "source_url", "license", "license_url",
                        "collected_at", "reviewed_by")
            for key in required:
                value = source.get(key)
                if not isinstance(value, str) or not value.strip():
                    errors.append(f"{prefix}.{key} is required")
            if source.get("license_review_status") != "verified":
                errors.append(f"{prefix}.license_review_status must be verified")
            if source.get("license") in (None, "", "unknown"):
                errors.append(f"{prefix}.license must be a declared license")

    outputs = manifest.get("outputs")
    required_splits = ("train.jsonl", "validation.jsonl", "test.jsonl")
    if not isinstance(outputs, dict):
        errors.append("manifest.outputs is missing split checksums")
    else:
        for name in required_splits:
            entry = outputs.get(name)
            if not isinstance(entry, dict):
                errors.append(f"outputs.{name} is missing")
                continue
            path = split_dir / name
            if not path.is_file():
                errors.append(f"split file missing: {path}")
                continue
            expected = entry.get("sha256")
            actual = sha256_file(path)
            if expected != actual:
                errors.append(f"checksum mismatch: {name}")
            records = sum(1 for line in path.open("r", encoding="utf-8") if line.strip())
            if records != entry.get("records"):
                errors.append(f"record count mismatch: {name}")
            if records == 0:
                errors.append(f"split is empty: {name}")

    if manifest.get("format_version", 0) < 3:
        errors.append("manifest format_version 3 or newer is required")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    errors = validate_release(manifest, args.split_dir)
    result = {
        "release_ready": not errors,
        "dataset": manifest.get("dataset"),
        "errors": errors,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\\n",
                               encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
