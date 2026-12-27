import json
import subprocess
import sys
from pathlib import Path

from scripts.validate_source_registry import validate_registry


def _entry(source_id: str = "source-1") -> dict:
    return {
        "source_id": source_id,
        "source_url": "https://datasets.example.org/source",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "terms_url": "https://datasets.example.org/terms",
        "collected_at": "2026-12-10",
        "license_review_status": "pending",
    }


def test_valid_registry_matches_input_by_basename() -> None:
    assert validate_registry({"source.jsonl": _entry()}, ["/tmp/raw/source.jsonl"]) == []


def test_missing_source_mapping_and_invalid_fields_fail() -> None:
    entry = _entry()
    entry["source_url"] = "not-a-url"
    entry["collected_at"] = "yesterday"
    errors = validate_registry({"source.jsonl": entry}, ["/tmp/raw/other.jsonl"])
    assert any("source_url must be an absolute" in error for error in errors)
    assert any("collected_at must use YYYY-MM-DD" in error for error in errors)
    assert any("no matching registry entry" in error for error in errors)


def test_verified_entry_requires_reviewer_and_ids_are_unique() -> None:
    first = _entry("same")
    first["license_review_status"] = "verified"
    second = _entry("same")
    errors = validate_registry({"a": first, "b": second})
    assert any("reviewed_by is required" in error for error in errors)
    assert any("source_id values must be unique" in error for error in errors)


def test_cli_writes_machine_readable_report(tmp_path: Path) -> None:
    metadata = tmp_path / "sources.json"
    report = tmp_path / "report.json"
    metadata.write_text(json.dumps({"*": _entry()}), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "validate_source_registry.py"
    subprocess.run([sys.executable, str(script), "--metadata", str(metadata),
                    "--input", "raw/train.jsonl", "--report", str(report)], check=True)
    assert json.loads(report.read_text(encoding="utf-8"))["valid"] is True


def test_mixture_baseline_source_configs_match_review_register() -> None:
    root = Path(__file__).resolve().parents[1]
    mixture = json.loads(
        (root / "configs" / "mixture" / "agi-100m-v1.json").read_text(encoding="utf-8")
    )
    review = json.loads(
        (root / "corpus" / "source-review-register.v1.json").read_text(encoding="utf-8")
    )

    for category in mixture["categories"]:
        source_id = category["source"]
        source = review[source_id]
        config = category.get("config") or "default-config"
        assert category["revision"] == source["dataset_revision"], source_id
        assert config in source["configs"], (source_id, config)


def test_mixture_category_ids_match_acquisition_quota_snapshot() -> None:
    root = Path(__file__).resolve().parents[1]
    mixture = json.loads(
        (root / "configs" / "mixture" / "agi-100m-v1.json").read_text(encoding="utf-8")
    )
    quota = json.loads(
        (root / "corpus" / "mixture" / "quota-gap-snapshot-49121354289.v1.json").read_text(
            encoding="utf-8"
        )
    )
    mixture_ids = {item["id"] for item in mixture["categories"]}
    quota_ids = set(quota["categories"])
    assert mixture_ids == quota_ids
    assert len(mixture_ids) == len(mixture["categories"])
    assert abs(sum(item["weight"] for item in mixture["categories"]) - 1.0) < 1e-12
