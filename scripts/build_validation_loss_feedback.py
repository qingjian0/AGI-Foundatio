"""Build scheduler-compatible per-category validation-loss ratios from fixed observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

OBSERVATION_SCHEMA = "agi100m-domain-validation-observation-v1"
AUDIT_FEEDBACK_SCHEMA = "agi-100m-weighted-audit-feedback-v1"
FEEDBACK_SCHEMA = "agi100m-combined-mixture-feedback-v1"


def _finite_positive(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return result


def load_observations(path: Path) -> list[dict[str, Any]]:
    records = []
    context = None
    context_sha = None
    expected_categories = None
    previous_step = -1
    previous_tokens = -1
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank observation line")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict) or row.get("schema_version") != OBSERVATION_SCHEMA:
                raise ValueError(f"{path}:{line_number}: unsupported observation schema")
            row_context = row.get("context")
            if not isinstance(row_context, dict):
                raise TypeError(f"{path}:{line_number}: context must be an object")
            required_context = {
                "training_mixture_manifest_sha256": 64,
                "validation_mixture_manifest_sha256": 64,
                "tokenizer_sha256": 64,
                "model_config_sha256": 64,
            }
            for field, length in required_context.items():
                value = row_context.get(field)
                if not isinstance(value, str) or len(value) != length:
                    raise ValueError(f"{path}:{line_number}: invalid context {field}")
            for field in ("sequence_length", "batch_size", "eval_batches", "validation_seed"):
                value = row_context.get(field)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"{path}:{line_number}: invalid context {field}")
            if (
                row_context["sequence_length"] < 2
                or row_context["batch_size"] < 1
                or row_context["eval_batches"] < 1
            ):
                raise ValueError(f"{path}:{line_number}: invalid sequence/evaluation settings")
            expected_context_sha = hashlib.sha256(
                json.dumps(row_context, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if row.get("context_sha256") != expected_context_sha:
                raise ValueError(f"{path}:{line_number}: context SHA-256 mismatch")
            if context is None:
                context = row_context
                context_sha = expected_context_sha
            elif row_context != context or row.get("context_sha256") != context_sha:
                raise ValueError("validation observations mix different datasets/models/settings")

            step = row.get("step")
            tokens_seen = row.get("tokens_seen")
            if (
                isinstance(step, bool) or not isinstance(step, int) or step < 0
                or isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int)
                or tokens_seen < 0
            ):
                raise ValueError(f"{path}:{line_number}: invalid step/tokens_seen")
            if step <= previous_step or tokens_seen < previous_tokens:
                raise ValueError("validation observation steps and tokens_seen must be monotonic")
            losses = row.get("domain_validation_loss")
            if not isinstance(losses, dict) or not losses:
                raise ValueError(f"{path}:{line_number}: domain_validation_loss is required")
            if expected_categories is None:
                expected_categories = set(losses)
            elif set(losses) != expected_categories:
                raise ValueError("validation category sets must remain identical")
            for category, value in losses.items():
                if not isinstance(category, str) or not category:
                    raise ValueError("validation category names must be non-empty strings")
                _finite_positive(value, f"{category}.loss")
            if not records and (step != 0 or tokens_seen != 0):
                raise ValueError("validation history must start with the step-0 baseline")
            records.append(row)
            previous_step = step
            previous_tokens = tokens_seen
    _validate_observation_records(records)
    return records


def _validate_observation_records(
    observations: list[dict[str, Any]],
) -> None:
    if len(observations) < 2:
        raise ValueError("at least two validation observations are required")
    baseline = observations[0]
    if not isinstance(baseline, dict):
        raise TypeError("validation observation rows must be objects")
    context = baseline.get("context")
    if not isinstance(context, dict):
        raise TypeError("validation observation context must be an object")
    context_sha256 = baseline.get("context_sha256")
    expected_context_sha256 = hashlib.sha256(
        json.dumps(context, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if context_sha256 != expected_context_sha256:
        raise ValueError("validation context SHA-256 mismatch")
    expected_categories = None
    previous_step = -1
    previous_tokens = -1
    for index, row in enumerate(observations, 1):
        if not isinstance(row, dict) or row.get("schema_version") != OBSERVATION_SCHEMA:
            raise ValueError(f"validation observation {index} has an unsupported schema")
        if row.get("context") != context:
            raise ValueError("validation observations mix different datasets/models/settings")
        row_context_sha256 = hashlib.sha256(
            json.dumps(row["context"], sort_keys=True).encode("utf-8")
        ).hexdigest()
        if row.get("context_sha256") != row_context_sha256 or row_context_sha256 != context_sha256:
            raise ValueError("validation context SHA-256 mismatch")
        step = row.get("step")
        tokens_seen = row.get("tokens_seen")
        if (
            isinstance(step, bool) or not isinstance(step, int) or step < 0
            or isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int)
            or tokens_seen < 0
        ):
            raise ValueError(f"validation observation {index} has invalid step/tokens_seen")
        if step <= previous_step or tokens_seen < previous_tokens:
            raise ValueError("validation observation steps and tokens_seen must be monotonic")
        losses = row.get("domain_validation_loss")
        if not isinstance(losses, dict) or not losses:
            raise ValueError(f"validation observation {index} requires domain_validation_loss")
        categories = set(losses)
        if expected_categories is None:
            expected_categories = categories
        elif categories != expected_categories:
            raise ValueError("validation category sets must remain identical")
        for category, loss in losses.items():
            if not isinstance(category, str) or not category:
                raise ValueError("validation category names must be non-empty strings")
            _finite_positive(loss, f"{category}.loss")
        if index == 1 and (step != 0 or tokens_seen != 0):
            raise ValueError("validation history must start with the step-0 baseline")
        previous_step = step
        previous_tokens = tokens_seen
    if observations[-1]["step"] <= 0:
        raise ValueError("validation history requires a later observation after step-0 baseline")
    if observations[-1]["tokens_seen"] <= observations[0]["tokens_seen"]:
        raise ValueError("validation history must include a later training-token observation")


def build_validation_feedback(
    observations: list[dict[str, Any]],
    *,
    audit_feedback: dict[str, Any] | None = None,
    observations_sha256: str | None = None,
    audit_feedback_sha256: str | None = None,
) -> dict[str, Any]:
    _validate_observation_records(observations)
    baseline = observations[0]
    current = observations[-1]
    context = baseline["context"]
    base_losses = baseline["domain_validation_loss"]
    current_losses = current["domain_validation_loss"]
    if audit_feedback is not None:
        if audit_feedback.get("schema_version") != AUDIT_FEEDBACK_SCHEMA:
            raise ValueError("audit feedback has an unsupported schema_version")
        if not isinstance(audit_feedback.get("categories"), dict):
            raise TypeError("audit feedback categories must be an object")

    categories = {}
    ratios = {}
    for category in sorted(base_losses):
        base = _finite_positive(base_losses[category], f"{category}.baseline_loss")
        observed = _finite_positive(current_losses[category], f"{category}.current_loss")
        ratio = observed / base
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"{category}.validation_loss_ratio is invalid")
        categories[category] = {"validation_loss_ratio": ratio}
        ratios[category] = {
            "baseline_loss": base,
            "current_loss": observed,
            "validation_loss_ratio": ratio,
        }

    if audit_feedback is not None:
        for category, values in audit_feedback["categories"].items():
            if category not in categories:
                raise ValueError(
                    f"audit feedback category {category!r} is absent from validation history"
                )
            if not isinstance(values, dict):
                raise TypeError(f"audit feedback for {category!r} must be an object")
            overlap = set(categories[category]) & set(values)
            if overlap:
                raise ValueError(f"audit feedback collides with validation fields: {sorted(overlap)}")
            categories[category].update(values)

    return {
        "schema_version": FEEDBACK_SCHEMA,
        "status": "candidate_validation_feedback_not_training_approval",
        "categories": categories,
        "validation": {
            "baseline_step": baseline["step"],
            "baseline_tokens_seen": baseline["tokens_seen"],
            "current_step": current["step"],
            "current_tokens_seen": current["tokens_seen"],
            "context": context,
            "context_sha256": baseline["context_sha256"],
            "category_loss_ratios": ratios,
            "metric": (
                "current per-category held-out validation loss divided by the "
                "same category's step-0 held-out validation loss"
            ),
        },
        "inputs": {
            "validation_observations_sha256": observations_sha256,
            "audit_feedback_sha256": audit_feedback_sha256,
        },
        "policy": {
            "training_approval": False,
            "source_rights_approval": False,
            "baseline_must_be_step_zero": True,
            "missing_audit_feedback_means_neutral": True,
            "scheduler_input": "categories.<category>.validation_loss_ratio",
            "interpretation": (
                "A higher ratio means less relative loss reduction from the "
                "same category-specific initialization baseline."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--audit-feedback", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    observations = load_observations(args.observations)
    audit_feedback = (
        json.loads(args.audit_feedback.read_text(encoding="utf-8"))
        if args.audit_feedback else None
    )
    result = build_validation_feedback(
        observations,
        audit_feedback=audit_feedback,
        observations_sha256=hashlib.sha256(args.observations.read_bytes()).hexdigest(),
        audit_feedback_sha256=(
            hashlib.sha256(args.audit_feedback.read_bytes()).hexdigest()
            if args.audit_feedback else None
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "current_step": result["validation"]["current_step"],
        "categories": len(result["categories"]),
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
