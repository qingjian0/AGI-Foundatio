"""Evaluate event retrieval baselines on explicit AMA-Bench turn references."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agi_ai.ama_bench import AMA_DATASET_REVISION, AMA_SCHEMA, evaluate_retrieval, sha256_file


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(value)
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    summary_path = args.manifest_dir / "summary.json"
    episodes_path = args.manifest_dir / "episodes.jsonl"
    tasks_path = args.manifest_dir / "tasks.jsonl"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema_version") != AMA_SCHEMA:
        raise ValueError("unsupported AMA manifest schema")
    if summary.get("dataset_revision") != AMA_DATASET_REVISION:
        raise ValueError("dataset revision does not match pinned AMA-Bench revision")
    if summary.get("official_split") != "test" or summary.get("training_eligible") is not False:
        raise ValueError("AMA-Bench manifest must remain held-out and training-ineligible")
    if sha256_file(episodes_path) != summary.get("episodes_sha256"):
        raise ValueError("episodes manifest digest mismatch")
    if sha256_file(tasks_path) != summary.get("tasks_sha256"):
        raise ValueError("tasks manifest digest mismatch")
    episodes_list = _read_jsonl(episodes_path)
    tasks = _read_jsonl(tasks_path)
    episodes = {row["episode_id"]: row for row in episodes_list}
    if len(episodes) != len(episodes_list) or len(tasks) != summary.get("task_count"):
        raise ValueError("manifest count or episode uniqueness mismatch")
    raw_top_k = [value.strip() for value in args.top_k.split(",") if value.strip()]
    if not raw_top_k or any(not value.isdigit() or int(value) < 1 for value in raw_top_k):
        raise ValueError("--top-k must be a comma-separated list of positive integers")
    top_k = tuple(sorted({int(value) for value in raw_top_k}))
    metrics = evaluate_retrieval(episodes, tasks, top_k=top_k)
    qa_types = Counter(task["qa_type"] for task in tasks)
    return {
        "schema_version": "anc-ama-bench-retrieval-eval-v1",
        "dataset_id": summary["dataset_id"],
        "dataset_revision": summary["dataset_revision"],
        "dataset_file": summary["dataset_file"],
        "dataset_license": summary["dataset_license"],
        "source_sha256": summary["source_sha256"],
        "episodes_manifest_sha256": summary["episodes_sha256"],
        "tasks_manifest_sha256": summary["tasks_sha256"],
        "episode_count": len(episodes),
        "task_count": len(tasks),
        "qa_type_counts": dict(sorted(qa_types.items())),
        "answer_used_for_retrieval": False,
        "model_inference_performed": False,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--top-k", default="1,5,10")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
