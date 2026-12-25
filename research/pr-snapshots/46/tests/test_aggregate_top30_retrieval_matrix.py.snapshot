"""Tests for paired-seed Top-30 retrieval report aggregation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.aggregate_top30_retrieval_matrix import (
    EXPECTED_SEEDS,
    EXPECTED_SPLITS,
    aggregate_reports,
    render_markdown,
)


def _fixture_reports(registry: dict, report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    hashes = {seed: f"{seed:064x}" for seed in EXPECTED_SEEDS}
    for candidate in registry["candidates"]:
        candidate_id = candidate["candidate_id"]
        catalog = "v2" if candidate_id.startswith("V2-") else "v1"
        runs = []
        for seed in EXPECTED_SEEDS:
            score = 0.2 + (candidate["rank"] % 10) / 100 + (seed % 7) / 1000
            runs.append({
                "seed": seed,
                "candidate_id": candidate_id,
                "dataset_sha256": hashes[seed],
                "protocol": {
                    "steps": 400,
                    "context_length_common": 512,
                },
                "parameters": {
                    "actual_trainable": 129600,
                    "compiler_formula": 129600,
                },
                "evaluation": {
                    split: {"exact_match": min(1.0, score + index / 100)}
                    for index, split in enumerate(EXPECTED_SPLITS)
                },
            })
        report = {
            "schema_version": "top30-retrieval-matrix-v1",
            "status": "COMPLETED",
            "candidate_id": candidate_id,
            "catalog": catalog,
            "family": candidate["family"],
            "steps_per_seed": 400,
            "runs": runs,
        }
        (report_dir / f"{candidate_id}.json").write_text(
            json.dumps(report), encoding="utf-8"
        )


@pytest.fixture
def registry() -> dict:
    path = Path("experiments/architecture-search/top30-unified-registry-v1.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_aggregate_requires_complete_30_candidate_matrix(registry: dict, tmp_path: Path) -> None:
    _fixture_reports(registry, tmp_path)
    result = aggregate_reports(registry, tmp_path)
    assert result["status"] == "PASS"
    assert result["candidate_count"] == 30
    assert result["seed_count"] == 3
    assert set(result["dataset_hash_consistency"]) == {"17", "29", "43"}
    assert all(len(row["per_seed"]) == 3 for row in result["candidates"])
    assert all(set(row["task_ranks"]) == set(EXPECTED_SPLITS) for row in result["candidates"])
    assert "not a general intelligence ranking" in result["ranking_warning"]


def test_aggregate_fails_on_missing_candidate_report(registry: dict, tmp_path: Path) -> None:
    _fixture_reports(registry, tmp_path)
    (tmp_path / f"{registry['candidates'][0]['candidate_id']}.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing candidate report"):
        aggregate_reports(registry, tmp_path)


def test_aggregate_fails_on_cross_candidate_manifest_mismatch(registry: dict, tmp_path: Path) -> None:
    _fixture_reports(registry, tmp_path)
    path = tmp_path / f"{registry['candidates'][0]['candidate_id']}.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["runs"][0]["dataset_sha256"] = "f" * 64
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset manifest mismatch"):
        aggregate_reports(registry, tmp_path)


def test_aggregate_fails_on_parameter_formula_drift(registry: dict, tmp_path: Path) -> None:
    _fixture_reports(registry, tmp_path)
    path = tmp_path / f"{registry['candidates'][0]['candidate_id']}.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["runs"][0]["parameters"]["actual_trainable"] += 1
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="parameter mismatch"):
        aggregate_reports(registry, tmp_path)


def test_markdown_uses_per_task_metrics_and_pareto(registry: dict, tmp_path: Path) -> None:
    _fixture_reports(registry, tmp_path)
    result = aggregate_reports(registry, tmp_path)
    markdown = render_markdown(result)
    assert "Assignment" in markdown
    assert "Unknown" in markdown
    assert "Pareto" in markdown
