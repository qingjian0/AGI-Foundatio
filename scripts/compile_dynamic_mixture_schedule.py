"""Compile proxy-loss mixture windows into the trainer's pinned runtime schema.

The output remains a candidate schedule; compilation does not approve corpus release.
"""
# ruff: noqa: I001

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


DYNAMIC_SCHEMA = "agi100m-dynamic-mixture-schedule-v1"
DYNAMIC_STATUS = "bounded_proxy_schedule_report_only"
RUNTIME_SCHEMA = "agi100m-mixture-schedule-v1"
RUNTIME_STATUS = "candidate_schedule_only_not_training_approval"
MIXTURE_SCHEMA = "agi100m-category-mixture-manifest-v1"


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _canonical_dynamic_sha256(payload: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    canonical = json.dumps(
        unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return _sha256(canonical)


def _positive_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return result


def compile_dynamic_schedule(
    dynamic_schedule: dict[str, Any],
    training_manifest: dict[str, Any],
    *,
    dynamic_schedule_bytes: bytes,
    training_manifest_bytes: bytes,
) -> dict[str, Any]:
    """Convert dynamic windows into the existing runtime switch-point schema."""
    if not isinstance(dynamic_schedule, dict):
        raise TypeError("dynamic schedule must be a JSON object")
    if not isinstance(training_manifest, dict):
        raise TypeError("training mixture manifest must be a JSON object")
    if json.loads(dynamic_schedule_bytes.decode("utf-8")) != dynamic_schedule:
        raise ValueError("dynamic schedule bytes do not encode the supplied object")
    if json.loads(training_manifest_bytes.decode("utf-8")) != training_manifest:
        raise ValueError("training manifest bytes do not encode the supplied object")

    if dynamic_schedule.get("schema_version") != DYNAMIC_SCHEMA:
        raise ValueError(f"dynamic schedule schema_version must be {DYNAMIC_SCHEMA!r}")
    if dynamic_schedule.get("status") != DYNAMIC_STATUS:
        raise ValueError(f"dynamic schedule status must be {DYNAMIC_STATUS!r}")
    required_gates = (
        "source_rights_verified",
        "privacy_review_complete",
        "human_quality_review_complete",
        "deduplication_complete",
        "benchmark_contamination_review_complete",
        "split_isolation_verified",
    )
    release_gates = dynamic_schedule.get("release_gates")
    if not isinstance(release_gates, dict):
        raise ValueError("dynamic schedule requires embedded release_gates evidence")
    unresolved_gates = [name for name in required_gates if release_gates.get(name) is not True]
    if unresolved_gates:
        raise ValueError(f"dynamic schedule contains unresolved release gates: {', '.join(unresolved_gates)}")
    dynamic_sha = dynamic_schedule.get("manifest_sha256")
    if not _is_sha256(dynamic_sha) or dynamic_sha != _canonical_dynamic_sha256(dynamic_schedule):
        raise ValueError("dynamic schedule canonical manifest SHA-256 mismatch")
    if training_manifest.get("schema_version") != MIXTURE_SCHEMA:
        raise ValueError(f"training manifest schema_version must be {MIXTURE_SCHEMA!r}")
    tokenizer_sha = training_manifest.get("tokenizer_sha256")
    if not _is_sha256(tokenizer_sha):
        raise ValueError("training manifest requires a valid tokenizer_sha256")

    for identity_field in ("corpus_snapshot_id", "proxy_experiment_id"):
        identity = dynamic_schedule.get(identity_field)
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError(f"{identity_field} must be a non-empty immutable identifier")
    bounds = dynamic_schedule.get("bounds")
    if not isinstance(bounds, dict):
        raise TypeError("dynamic schedule requires baseline-relative bounds")
    lower = _positive_number(bounds.get("lower_multiplier"), "bounds.lower_multiplier")
    upper = _positive_number(bounds.get("upper_multiplier"), "bounds.upper_multiplier")
    if not (lower <= 1.0 <= upper):
        raise ValueError("dynamic schedule bounds must satisfy lower <= 1 <= upper")

    categories = training_manifest.get("categories")
    baseline = dynamic_schedule.get("baseline_shares")
    if not isinstance(categories, dict) or not categories:
        raise ValueError("training manifest requires non-empty categories")
    if not isinstance(baseline, dict) or set(baseline) != set(categories):
        raise ValueError("dynamic baseline categories must exactly match training manifest")
    manifest_weights: dict[str, float] = {}
    for name, entry in categories.items():
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            raise ValueError("training manifest categories must map names to objects")
        manifest_weights[name] = _positive_number(entry.get("weight"), f"{name}.weight")
    weight_total = sum(manifest_weights.values())
    normalized_baseline = {
        name: value / weight_total for name, value in manifest_weights.items()
    }
    parsed_baseline = {
        name: _positive_number(baseline[name], f"baseline_shares.{name}")
        for name in categories
    }
    if not math.isclose(sum(parsed_baseline.values()), 1.0, rel_tol=0, abs_tol=1e-8):
        raise ValueError("dynamic baseline shares must sum to 1.0")
    for name in categories:
        if not math.isclose(
            parsed_baseline[name], normalized_baseline[name], rel_tol=0, abs_tol=1e-8
        ):
            raise ValueError(
                f"dynamic baseline share for {name!r} differs from training manifest weight"
            )

    seed_count = dynamic_schedule.get("seed_count")
    tokens_per_window = dynamic_schedule.get("tokens_per_window")
    windows = dynamic_schedule.get("windows")
    target_tokens = dynamic_schedule.get("target_training_tokens")
    if isinstance(seed_count, bool) or not isinstance(seed_count, int) or seed_count < 3:
        raise ValueError("dynamic schedule requires at least three proxy seeds")
    if (
        isinstance(tokens_per_window, bool)
        or not isinstance(tokens_per_window, int)
        or tokens_per_window <= 0
    ):
        raise ValueError("tokens_per_window must be a positive integer")
    if not isinstance(windows, list) or not windows:
        raise ValueError("dynamic schedule requires non-empty windows")
    expected_budget = len(windows) * tokens_per_window
    if (
        isinstance(target_tokens, bool)
        or not isinstance(target_tokens, int)
        or target_tokens != expected_budget
    ):
        raise ValueError("dynamic target_training_tokens does not equal window budget")

    floors: dict[str, float] = {}
    for name, entry in categories.items():
        floor_raw = entry.get("min_weight", 0.0)
        if isinstance(floor_raw, bool) or not isinstance(floor_raw, (int, float)):
            raise TypeError(f"{name}.min_weight must be numeric")
        floor = float(floor_raw)
        if not math.isfinite(floor) or floor < 0 or floor >= 1:
            raise ValueError(f"{name}.min_weight must be finite and in [0, 1)")
        floors[name] = floor

    switch_points: list[dict[str, Any]] = []
    window_evidence: list[dict[str, Any]] = []
    expected_seed_ids: set[str] | None = None
    for index, window in enumerate(windows):
        if not isinstance(window, dict):
            raise TypeError(f"windows[{index}] must be an object")
        start = window.get("token_start")
        end = window.get("token_end_exclusive")
        if (
            isinstance(start, bool) or not isinstance(start, int)
            or isinstance(end, bool) or not isinstance(end, int)
            or start != index * tokens_per_window
            or end != (index + 1) * tokens_per_window
        ):
            raise ValueError("dynamic window token boundaries must be contiguous and ordered")
        shares = window.get("sampling_shares")
        quotas = window.get("token_quotas")
        losses = window.get("validation_loss_by_seed")
        if not isinstance(shares, dict) or set(shares) != set(categories):
            raise ValueError(f"windows[{index}] sampling_shares categories do not match manifest")
        if not isinstance(quotas, dict) or set(quotas) != set(categories):
            raise ValueError(f"windows[{index}] token_quotas categories do not match manifest")
        parsed_shares = {
            name: _positive_number(shares[name], f"windows[{index}].sampling_shares.{name}")
            for name in categories
        }
        share_total = sum(parsed_shares.values())
        if not math.isclose(share_total, 1.0, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"windows[{index}] sampling shares must sum to 1.0")
        for name in categories:
            if not (
                parsed_baseline[name] * lower - 1e-9
                <= parsed_shares[name]
                <= parsed_baseline[name] * upper + 1e-9
            ):
                raise ValueError(f"windows[{index}] share for {name!r} is outside configured bounds")
        quota_total = 0
        for name in categories:
            quota = quotas[name]
            if isinstance(quota, bool) or not isinstance(quota, int) or quota < 0:
                raise ValueError(f"windows[{index}].token_quotas.{name} must be non-negative int")
            quota_total += quota
            if abs(quota / tokens_per_window - parsed_shares[name]) > (1 / tokens_per_window + 1e-9):
                raise ValueError(f"windows[{index}] quota and sampling share disagree for {name!r}")
            if parsed_shares[name] + 1e-9 < floors[name]:
                raise ValueError(f"windows[{index}] weight for {name!r} is below min_weight")
        if quota_total != tokens_per_window:
            raise ValueError(f"windows[{index}] token quotas do not conserve the window budget")

        if not isinstance(losses, dict) or len(losses) != seed_count:
            raise ValueError(f"windows[{index}] requires exactly {seed_count} seed loss records")
        seed_ids = set(losses)
        if expected_seed_ids is None:
            expected_seed_ids = seed_ids
        elif seed_ids != expected_seed_ids:
            raise ValueError("dynamic schedule seed IDs must remain identical across windows")
        for seed_id, seed_losses in losses.items():
            if not isinstance(seed_id, str) or not seed_id or not isinstance(seed_losses, dict):
                raise ValueError(f"windows[{index}] contains an invalid seed loss record")
            if set(seed_losses) != set(categories):
                raise ValueError(f"windows[{index}] seed losses do not match manifest categories")
            for category, value in seed_losses.items():
                _positive_number(value, f"windows[{index}].{seed_id}.{category}")

        previous_shares = parsed_baseline if index == 0 else switch_points[-1]["category_weights"]
        l1_change = sum(
            abs(parsed_shares[name] - previous_shares[name]) for name in categories
        )
        # Match the runtime sampler's L1 cap to the exact candidate transition.
        max_l1_change = min(2.0, max(l1_change, 1e-12))
        switch_points.append({
            "at_tokens": start,
            "category_weights": parsed_shares,
            "max_l1_change": max_l1_change,
        })
        window_evidence.append({
            "window_index": index,
            "token_start": start,
            "token_end_exclusive": end,
            "token_quotas": {name: quotas[name] for name in sorted(categories)},
            "validation_loss_by_seed": losses,
        })

    return {
        "schema_version": RUNTIME_SCHEMA,
        "status": RUNTIME_STATUS,
        "mixture_manifest_sha256": _sha256(training_manifest_bytes),
        "source_snapshot_sha256": _sha256(dynamic_schedule_bytes),
        "source_dynamic_schedule_manifest_sha256": dynamic_sha,
        "source_corpus_snapshot_id": dynamic_schedule.get("corpus_snapshot_id"),
        "source_proxy_experiment_id": dynamic_schedule.get("proxy_experiment_id"),
        "source_release_gates": {name: True for name in required_gates},
        "source_seed_count": seed_count,
        "tokenizer_sha256": tokenizer_sha,
        "target_training_tokens": target_tokens,
        "switch_points": switch_points,
        "window_evidence": window_evidence,
        "policy": {
            "planner": "build_dynamic_mixture_schedule.py bounded_proxy_schedule",
            "clock": "cumulative_next_token_training_targets",
            "switch_semantics": "apply at token threshold; affects next batch",
            "category_weights_semantics": "sampling probabilities derived from window sampling_shares",
            "token_quotas_semantics": "planned quotas; stochastic sampler does not guarantee exact realized category counts",
            "release_approval": False,
            "training_approval": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamic-schedule", type=Path, required=True)
    parser.add_argument("--mixture-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dynamic_bytes = args.dynamic_schedule.read_bytes()
    manifest_bytes = args.mixture_manifest.read_bytes()
    dynamic = json.loads(dynamic_bytes.decode("utf-8"))
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    result = compile_dynamic_schedule(
        dynamic,
        manifest,
        dynamic_schedule_bytes=dynamic_bytes,
        training_manifest_bytes=manifest_bytes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "switch_points": len(result["switch_points"]),
        "mixture_manifest_sha256": result["mixture_manifest_sha256"],
        "source_dynamic_schedule_manifest_sha256": result["source_dynamic_schedule_manifest_sha256"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
