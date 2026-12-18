from __future__ import annotations

import json
import subprocess
from pathlib import Path

from scripts.profile_agi_100m_transformer_memory_ladder import profile_ladder


def test_transformer_ladder_marks_missing_report_as_failed(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    report = profile_ladder(
        lengths=(256,), threads=1, output_dir=tmp_path / "rungs"
    )

    assert report["status"] == "failed"
    assert report["completed_rungs"] == 0
    assert report["results"][0]["status"] == "failed"
    assert report["results"][0]["error"] == (
        "runtime command exited successfully but report is missing"
    )


def test_transformer_ladder_rejects_incomplete_runtime_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"status": "passed"}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    report = profile_ladder(
        lengths=(256,), threads=1, output_dir=tmp_path / "rungs"
    )

    assert report["status"] == "failed"
    assert "runtime report missing required fields" in report["results"][0]["error"]


def test_transformer_ladder_accepts_matching_finite_runtime_report(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_run(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({
                "schema_version": "agi-100m-family-runtime-smoke-v1",
                "status": "passed",
                "candidate_id": "A100-TRF-001",
                "sequence_length": 256,
                "forward_seconds": 1.25,
                "backward_seconds": 2.5,
                "peak_rss_bytes_after_backward": 123456,
                "finite_gradients": True,
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    report = profile_ladder(
        lengths=(256,), threads=1, output_dir=tmp_path / "rungs"
    )

    assert report["status"] == "passed"
    assert report["results"][0]["peak_rss_bytes_after_backward"] == 123456
    assert report["results"][0]["forward_seconds"] == 1.25
    assert report["results"][0]["backward_seconds"] == 2.5
