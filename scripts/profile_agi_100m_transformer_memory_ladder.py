"""Isolate Transformer full-context memory profiles by sequence-length rung."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_SCRIPT = ROOT / "scripts/smoke_test_agi_100m_family_runtime.py"
DEFAULT_LENGTHS = (256, 512, 1024, 2048)


def profile_ladder(
    *,
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
    threads: int = 1,
    output_dir: Path,
) -> dict[str, Any]:
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("lengths must contain positive sequence lengths")
    if tuple(sorted(set(lengths))) != lengths:
        raise ValueError("lengths must be unique and strictly increasing")
    if threads < 1:
        raise ValueError("threads must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for length in lengths:
        report_path = output_dir / f"transformer-context{length}-runtime.json"
        command = [
            sys.executable,
            str(RUNTIME_SCRIPT),
            "--candidate-id", "A100-TRF-001",
            "--sequence-length", str(length),
            "--threads", str(threads),
            "--output", str(report_path),
        ]
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        elapsed = time.perf_counter() - started
        row: dict[str, Any] = {
            "sequence_length": length,
            "return_code": completed.returncode,
            "elapsed_seconds": elapsed,
            "status": "passed" if completed.returncode == 0 else "failed",
        }
        if completed.returncode == 0 and report_path.exists():
            runtime = json.loads(report_path.read_text(encoding="utf-8"))
            required_fields = (
                "schema_version",
                "status",
                "candidate_id",
                "sequence_length",
                "forward_seconds",
                "backward_seconds",
                "peak_rss_bytes_after_backward",
                "finite_gradients",
            )
            missing_fields = [
                field for field in required_fields if field not in runtime
            ]
            if missing_fields:
                row["status"] = "failed"
                row["error"] = (
                    "runtime report missing required fields: "
                    + ", ".join(missing_fields)
                )
            elif (
                runtime["schema_version"] != "agi-100m-family-runtime-smoke-v1"
                or runtime["status"] != "passed"
                or runtime["candidate_id"] != "A100-TRF-001"
                or runtime["sequence_length"] != length
                or runtime["finite_gradients"] is not True
            ):
                row["status"] = "failed"
                row["error"] = "runtime report failed identity or evidence validation"
            else:
                row["runtime_report"] = runtime
                row["peak_rss_bytes_after_backward"] = runtime[
                    "peak_rss_bytes_after_backward"
                ]
                row["forward_seconds"] = runtime["forward_seconds"]
                row["backward_seconds"] = runtime["backward_seconds"]
                row["finite_gradients"] = runtime["finite_gradients"]
        else:
            row["status"] = "failed"
            row["stderr_tail"] = completed.stderr[-4000:]
            row["stdout_tail"] = completed.stdout[-2000:]
            if completed.returncode == 0:
                row["error"] = "runtime command exited successfully but report is missing"
        results.append(row)

    passed = [row for row in results if row["status"] == "passed"]
    return {
        "schema_version": "agi-100m-transformer-memory-ladder-v1",
        "candidate_id": "A100-TRF-001",
        "family": "transformer",
        "device": "cpu",
        "threads": threads,
        "tested_sequence_lengths": list(lengths),
        "completed_rungs": len(passed),
        "total_rungs": len(lengths),
        "status": "passed" if len(passed) == len(lengths) else (
            "partial" if passed else "failed"
        ),
        "evidence_boundary": (
            "Each rung runs in a fresh subprocess; failed or OOM-killed rungs "
            "are recorded without erasing successful lower-context measurements. "
            "No optimizer step or formal training run."
        ),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/transformer-memory-ladder")
    parser.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    report = profile_ladder(
        lengths=tuple(args.lengths),
        threads=args.threads,
        output_dir=args.output_dir,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps({
        "status": report["status"],
        "completed_rungs": report["completed_rungs"],
        "total_rungs": report["total_rungs"],
        "results": [
            {
                "sequence_length": row["sequence_length"],
                "status": row["status"],
                "peak_rss_bytes_after_backward": row.get("peak_rss_bytes_after_backward"),
            }
            for row in report["results"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
