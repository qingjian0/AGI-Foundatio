"""Compile phase-aware heuristic mixtures into a pinned training schedule."""

# ruff: noqa: I001

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scripts.dynamic_mixture_scheduler import build_dynamic_mix


SCHEDULE_SCHEMA = "agi100m-mixture-schedule-v1"
SCHEDULE_STATUS = "candidate_schedule_only_not_training_approval"
MIXTURE_MANIFEST_SCHEMA = "agi100m-category-mixture-manifest-v1"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json(path: Path, field: str) -> tuple[Any, bytes]:
    raw = path.read_bytes()
    try:
        return json.loads(raw.decode("utf-8")), raw
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{field} must contain valid UTF-8 JSON") from exc


def build_mixture_schedule(
    snapshot: dict[str, Any],
    training_manifest: dict[str, Any],
    snapshot_bytes: bytes,
    training_manifest_bytes: bytes,
    stages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a deterministic, token-threshold schedule bound to one training manifest."""
    snapshot_categories = snapshot.get("categories")
    manifest_categories = training_manifest.get("categories")
    budget = snapshot.get("target_training_tokens")
    if not isinstance(snapshot_categories, dict) or not snapshot_categories:
        raise ValueError("snapshot requires non-empty categories")
    if not isinstance(manifest_categories, dict) or not manifest_categories:
        raise ValueError("training manifest requires non-empty categories")
    if set(snapshot_categories) != set(manifest_categories):
        raise ValueError("snapshot and training manifest category sets must match")
    if training_manifest.get("schema_version") != MIXTURE_MANIFEST_SCHEMA:
        raise ValueError(f"training manifest schema_version must be {MIXTURE_MANIFEST_SCHEMA!r}")
    tokenizer_sha = training_manifest.get("tokenizer_sha256")
    if not isinstance(tokenizer_sha, str) or len(tokenizer_sha) != 64:
        raise ValueError("training manifest requires tokenizer_sha256")
    source_snapshot = snapshot.get("source_snapshot")
    snapshot_tokenizer_sha = (
        source_snapshot.get("tokenizer_sha256")
        if isinstance(source_snapshot, dict)
        else snapshot.get("tokenizer_sha256")
    )
    if not isinstance(snapshot_tokenizer_sha, str) or len(snapshot_tokenizer_sha) != 64:
        raise ValueError("quota snapshot requires its tokenizer SHA-256")
    if snapshot_tokenizer_sha != tokenizer_sha:
        raise ValueError("quota snapshot and training mixture must use the same tokenizer SHA-256")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("snapshot target_training_tokens must be a positive integer")

    if not isinstance(stages, list) or not stages:
        raise ValueError("stages must be a non-empty list")

    switch_points = []
    stage_metadata = []
    previous_tokens = -1
    previous_progress = -1.0
    for index, stage in enumerate(stages):
        field = f"stages[{index}]"
        if not isinstance(stage, dict):
            raise TypeError(f"{field} must be an object")

        at_tokens = stage.get("at_tokens")
        if isinstance(at_tokens, bool) or not isinstance(at_tokens, int) or at_tokens < 0:
            raise ValueError(f"{field}.at_tokens must be a non-negative integer")
        if at_tokens <= previous_tokens:
            raise ValueError("stage at_tokens must be strictly increasing")
        if index == 0 and at_tokens != 0:
            raise ValueError("the first stage must start at token 0")
        if at_tokens > budget:
            raise ValueError(f"{field}.at_tokens exceeds target_training_tokens")
        previous_tokens = at_tokens

        phase = stage.get("phase")
        raw_progress = stage.get("progress", at_tokens / budget)
        if isinstance(raw_progress, bool) or not isinstance(raw_progress, (int, float)):
            raise TypeError(f"{field}.progress must be numeric")
        progress = float(raw_progress)
        if not math.isfinite(progress) or not 0.0 <= progress <= 1.0:
            raise ValueError(f"{field}.progress must be in [0, 1]")
        if progress < previous_progress:
            raise ValueError("stage progress must be non-decreasing")
        previous_progress = progress

        feedback = stage.get("feedback")
        if feedback is not None and not isinstance(feedback, dict):
            raise TypeError(f"{field}.feedback must be an object")

        raw_max_l1 = stage.get("max_l1_change", 2.0 if index == 0 else 0.10)
        if isinstance(raw_max_l1, bool) or not isinstance(raw_max_l1, (int, float)):
            raise TypeError(f"{field}.max_l1_change must be numeric")
        max_l1_change = float(raw_max_l1)
        if not math.isfinite(max_l1_change) or not 0.0 < max_l1_change <= 2.0:
            raise ValueError(f"{field}.max_l1_change must be in (0, 2]")

        plan = build_dynamic_mix(
            snapshot,
            feedback,
            phase=phase,
            progress=progress,
        )
        weights = plan["category_weights"]
        if set(weights) != set(manifest_categories):
            raise ValueError(f"{field} planner output categories do not match training manifest")

        switch_points.append({
            "at_tokens": at_tokens,
            "category_weights": weights,
            "max_l1_change": max_l1_change,
        })
        stage_metadata.append({
            "at_tokens": at_tokens,
            "phase": phase,
            "progress": progress,
            "max_l1_change": max_l1_change,
            "feedback_sha256": plan["feedback_sha256"],
            "input_snapshot_sha256": plan["input_snapshot_sha256"],
            "category_percentages": plan["category_percentages"],
            "diagnostics": plan["diagnostics"],
        })

    return {
        "schema_version": SCHEDULE_SCHEMA,
        "status": SCHEDULE_STATUS,
        "mixture_manifest_sha256": _sha256_bytes(training_manifest_bytes),
        "source_snapshot_sha256": _sha256_bytes(snapshot_bytes),
        "source_snapshot_id": snapshot.get("snapshot_id"),
        "target_training_tokens": budget,
        "switch_points": switch_points,
        "stage_metadata": stage_metadata,
        "policy": {
            "planner": "dynamic_mixture_scheduler.py heuristic-v1",
            "clock": "cumulative_next_token_training_targets",
            "switch_semantics": "apply after reaching threshold; affects next batch",
            "progress_default": "at_tokens / target_training_tokens",
            "feedback_missing_means_neutral": True,
            "training_approval": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--mixture-manifest", type=Path, required=True)
    parser.add_argument("--stages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    snapshot, snapshot_bytes = _read_json(args.snapshot, "snapshot")
    manifest, manifest_bytes = _read_json(args.mixture_manifest, "mixture-manifest")
    stages, _ = _read_json(args.stages, "stages")
    if isinstance(stages, dict):
        stages = stages.get("stages")
    if not isinstance(snapshot, dict) or not isinstance(manifest, dict):
        raise TypeError("snapshot and mixture manifest must be JSON objects")

    result = build_mixture_schedule(
        snapshot,
        manifest,
        snapshot_bytes,
        manifest_bytes,
        stages,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "switch_points": len(result["switch_points"]),
        "mixture_manifest_sha256": result["mixture_manifest_sha256"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
