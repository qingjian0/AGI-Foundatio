"""Tests for deterministic aggregation of Hugging Face benchmark reports."""

import json
from pathlib import Path

from scripts.compare_hf_backbone_reports import collect_reports


def test_collect_reports_joins_smoke_and_cognitive_runs(tmp_path: Path) -> None:
    smoke = {
        "model_id": "HuggingFaceTB/SmolLM2-135M",
        "revision": "abc123",
        "model_parameter_count": 134500000,
        "device": "cuda",
        "dtype": "torch.float16",
        "load_seconds": 2.0,
        "peak_cuda_memory_bytes": 1000,
        "tokenizer_id": "HuggingFaceTB/SmolLM2-135M",
        "tokenizer_revision": "abc123",
        "samples": [
            {"generated_tokens_per_second": 10.0},
            {"generated_tokens_per_second": 20.0},
        ],
    }
    cognitive = {
        "model_id": "HuggingFaceTB/SmolLM2-135M",
        "revision": "abc123",
        "model_parameter_count": 134500000,
        "seed": 17,
        "device": "cuda",
        "metrics": {
            "train/task_a": {"exact_match": 0.8},
            "train/task_b": {"exact_match": 0.6},
            "ood/task_a": {"exact_match": 0.4},
            "ood/task_b": {"exact_match": 0.2},
        },
    }
    (tmp_path / "smollm-smoke.json").write_text(json.dumps(smoke), encoding="utf-8")
    cognitive_dir = tmp_path / "hf-cognitive"
    cognitive_dir.mkdir()
    (cognitive_dir / "smollm-seed-17-summary.json").write_text(
        json.dumps(cognitive), encoding="utf-8"
    )

    report = collect_reports(tmp_path)

    assert report["smoke_report_count"] == 1
    assert report["cognitive_report_count"] == 1
    model = report["models"][0]
    assert model["model_id"] == "HuggingFaceTB/SmolLM2-135M"
    assert model["seed_count"] == 1
    assert model["mean_tokens_per_second"] == 15.0
    assert model["mean_train_macro_exact_match"] == 0.7
    assert round(model["mean_ood_macro_exact_match"], 8) == 0.3
    assert round(model["mean_ood_gap"], 8) == 0.4


def test_collect_reports_keeps_missing_metrics_as_none(tmp_path: Path) -> None:
    (tmp_path / "pythia-smoke.json").write_text(
        json.dumps({
            "model_id": "EleutherAI/pythia-160m",
            "revision": "main",
            "samples": [],
        }),
        encoding="utf-8",
    )
    model = collect_reports(tmp_path)["models"][0]
    assert model["mean_ood_macro_exact_match"] is None
    assert model["mean_tokens_per_second"] is None


def test_collect_reports_rejects_non_object_json(tmp_path: Path) -> None:
    (tmp_path / "broken-smoke.json").write_text("[]", encoding="utf-8")
    try:
        collect_reports(tmp_path)
    except ValueError as error:
        assert "JSON object" in str(error)
    else:
        raise AssertionError("expected malformed report to be rejected")
