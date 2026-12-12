"""Plan deterministic token quotas from an acquisition audit.

This utility performs arithmetic only. It does not approve, filter, or rewrite corpus data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def allocate_integer_quotas(weights: dict[str, float], total_tokens: int) -> dict[str, int]:
    """Allocate an integer budget with the largest-remainder method."""
    if not isinstance(total_tokens, int) or isinstance(total_tokens, bool) or total_tokens <= 0:
        raise ValueError("total_tokens must be a positive integer")
    if not weights:
        raise ValueError("weights must be a non-empty object")
    normalized: dict[str, float] = {}
    for name, raw in weights.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"weight for {name!r} must be numeric")
        value = float(raw)
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"weight for {name!r} must be finite and non-negative")
        normalized[name] = value
    weight_sum = sum(normalized.values())
    if weight_sum <= 0:
        raise ValueError("weights must sum to a positive value")
    exact = {name: total_tokens * value / weight_sum for name, value in normalized.items()}
    quotas = {name: int(value) for name, value in exact.items()}
    remainder = total_tokens - sum(quotas.values())
    order = sorted(normalized, key=lambda name: (-(exact[name] - quotas[name]), name))
    for name in order[:remainder]:
        quotas[name] += 1
    return dict(sorted(quotas.items()))


def _category_actual(raw: dict[str, Any], name: str) -> int:
    value = raw.get("actual_tokens", raw.get("actual_tokens_with_eos"))
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"category {name!r} requires integer actual_tokens or actual_tokens_with_eos")
    if value < 0:
        raise ValueError(f"category {name!r} has negative actual token count")
    return value


def build_report(audit: dict[str, Any], training_budget: int | None = None) -> dict[str, Any]:
    """Return deterministic quota gaps from either legacy or acquisition-audit fields."""
    raw_categories = audit.get("categories")
    if not isinstance(raw_categories, dict) or not raw_categories:
        raise ValueError("audit must contain a non-empty categories object")

    actuals: dict[str, int] = {}
    weights: dict[str, float] = {}
    explicit_targets: dict[str, int] = {}
    for name, raw in sorted(raw_categories.items()):
        if not isinstance(raw, dict):
            raise TypeError(f"category {name!r} must be an object")
        actuals[name] = _category_actual(raw, name)
        if "target_tokens" in raw:
            target = raw["target_tokens"]
            if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
                raise ValueError(f"category {name!r} has invalid target_tokens")
            explicit_targets[name] = target
        weight = raw.get("target_weight", raw.get("target_share"))
        if weight is not None:
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise TypeError(f"category {name!r} has invalid target_weight")
            if float(weight) < 0:
                raise ValueError(f"category {name!r} has negative target_weight")
            weights[name] = float(weight)

    budget = training_budget if training_budget is not None else audit.get("target_training_tokens")
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError("target_training_tokens must be a positive integer")
    if explicit_targets and len(explicit_targets) == len(actuals):
        targets = explicit_targets
        if budget is None:
            budget = sum(targets.values())
    elif budget is not None:
        if not weights:
            raise ValueError("target_weight is required for every category when a training budget is set")
        missing = set(actuals) - set(weights)
        if missing:
            raise ValueError(f"missing target_weight for categories: {sorted(missing)}")
        targets = allocate_integer_quotas(weights, budget)
    elif len(explicit_targets) == len(actuals):
        targets = explicit_targets
        budget = sum(targets.values())
    else:
        raise ValueError("provide target_training_tokens with target_weight, or target_tokens per category")

    current_total = sum(actuals.values())
    planned: dict[str, dict[str, Any]] = {}
    deficits = excesses = 0
    for name in sorted(actuals):
        actual, target = actuals[name], targets[name]
        deficit, excess = max(0, target - actual), max(0, actual - target)
        deficits += deficit
        excesses += excess
        planned[name] = {
            "actual_tokens": actual,
            "target_tokens": target,
            "actual_share": round(actual / current_total, 8) if current_total else 0.0,
            "target_share": round(target / budget, 8),
            "target_coverage": round(actual / target, 8),
            "additional_tokens_needed": deficit,
            "tokens_above_quota": excess,
            "provisional_keep_cap": min(actual, target),
        }

    declared_actual = audit.get("actual_tokens")
    if declared_actual is None:
        declared_matches = None
    elif isinstance(declared_actual, bool) or not isinstance(declared_actual, int):
        raise TypeError("audit actual_tokens must be an integer")
    else:
        declared_matches = declared_actual == current_total
    return {
        "schema_version": "agi100m-mixture-rebalance-plan-v2",
        "status": "planning_only_not_training_approval",
        "target_training_tokens": budget,
        "sum_of_category_targets": sum(targets.values()),
        "category_targets_match_total": sum(targets.values()) == budget,
        "current_category_token_total": current_total,
        "declared_audit_actual_tokens": declared_actual,
        "declared_actual_matches_category_sum": declared_matches,
        "overall_target_coverage": round(current_total / budget, 8),
        "additional_tokens_needed_before_downsampling": deficits,
        "existing_tokens_above_category_quotas": excesses,
        "net_growth_to_target_total": max(0, budget - current_total),
        "categories": planned,
        "limitations": [
            "Arithmetic only; does not validate semantic category labels.",
            "Does not verify source rights, privacy, quality, or benchmark contamination.",
            "Does not alter source artifacts or materialize training tensors.",
            "Quota outputs are planning manifests, not training approval.",
        ],
    }



def select_documents(
    index_path: Path, quotas: dict[str, int], seed: int, audit_sha256: str = ""
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select whole train documents by stable hash priority without exceeding category quotas."""
    digest = hashlib.sha256()
    with index_path.open("rb") as digest_handle:
        for chunk in iter(lambda: digest_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    input_digest = digest.hexdigest()
    if not quotas:
        raise ValueError("quotas must be a non-empty mapping")
    for category, quota in quotas.items():
        if not isinstance(category, str) or not category:
            raise ValueError("quota category names must be non-empty strings")
        if isinstance(quota, bool) or not isinstance(quota, int) or quota < 0:
            raise ValueError(f"quota for {category!r} must be a non-negative integer")
    candidates: dict[str, list[tuple[str, dict[str, Any], int]]] = {
        category: [] for category in quotas
    }
    with index_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{index_path}:{line_number} must be a JSON object")
            if row.get("split") != "train":
                raise ValueError(f"{index_path}:{line_number} is not split=train")
            category = row.get("primary_category")
            if category not in quotas:
                raise ValueError(f"{index_path}:{line_number} has missing or unknown primary_category")
            start, end = row.get("token_start"), row.get("token_end_exclusive")
            if (isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)
                or start < 0 or end <= start):
                raise ValueError(f"{index_path}:{line_number} has invalid token span")
            token_count = end - start
            identity_value = (
                row.get("content_sha256") or row.get("record_id") or row.get("document_index")
            )
            if not isinstance(identity_value, (str, int)) or not str(identity_value):
                raise ValueError(f"{index_path}:{line_number} requires a stable document identity")
            identity = str(identity_value)
            priority = hashlib.sha256(
                f"{seed}:{category}:{identity}".encode("utf-8")
            ).hexdigest()
            candidates[category].append((priority, row, token_count))

    selected: list[dict[str, Any]] = []
    category_report: dict[str, dict[str, int]] = {}
    for category in sorted(quotas):
        used = count = 0
        for priority, row, token_count in sorted(
            candidates[category], key=lambda item: (item[0], str(item[1].get("record_id", "")))
        ):
            if used + token_count > quotas[category]:
                continue
            selected.append({
                **row,
                "selection_seed": seed,
                "selection_priority_sha256": priority,
                "selected_token_count": token_count,
            })
            used += token_count
            count += 1
        category_report[category] = {
            "quota_tokens": quotas[category],
            "selected_documents": count,
            "selected_tokens": used,
            "unfilled_tokens": quotas[category] - used,
        }

    selected.sort(key=lambda row: (
        str(row.get("primary_category", "")),
        str(row.get("selection_priority_sha256", "")),
        str(row.get("record_id", "")),
    ))
    total_quota = sum(quotas.values())
    total_selected = sum(item["selected_tokens"] for item in category_report.values())
    return selected, {
        "schema_version": "agi100m-document-selection-v1",
        "status": "document_selection_manifest_only_not_training_approval",
        "input_document_index": str(index_path),
        "input_document_index_sha256": input_digest,
        "audit_sha256": audit_sha256 or None,
        "seed": seed,
        "target_training_tokens": total_quota,
        "selected_documents": len(selected),
        "selected_tokens": total_selected,
        "overall_budget_coverage": round(total_selected / total_quota, 8) if total_quota else 0.0,
        "categories": category_report,
        "limitations": [
            "Selects whole documents only; no document is truncated to fit a quota.",
            "Requires stable primary_category labels and a train-only document index; human-audit classifier quality separately.",
            "Does not validate source rights, privacy, semantic quality, or benchmark contamination.",
            "Does not materialize token tensors or modify source shards.",
        ],
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--training-budget", type=int)
    parser.add_argument("--document-index", type=Path)
    parser.add_argument("--selection-output", type=Path)
    parser.add_argument("--selection-report", type=Path)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    audit = json.loads(args.input.read_text(encoding="utf-8"))
    report = build_report(audit, args.training_budget)
    if args.document_index:
        if not args.selection_output or not args.selection_report:
            parser.error("--document-index requires --selection-output and --selection-report")
        selected, selection_report = select_documents(
            args.document_index,
            {name: item["target_tokens"] for name, item in report["categories"].items()},
            args.seed,
            hashlib.sha256(args.input.read_bytes()).hexdigest(),
        )
        args.selection_output.parent.mkdir(parents=True, exist_ok=True)
        with args.selection_output.open("w", encoding="utf-8") as handle:
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        args.selection_report.parent.mkdir(parents=True, exist_ok=True)
        args.selection_report.write_text(
            json.dumps(selection_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report["document_selection"] = selection_report
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
