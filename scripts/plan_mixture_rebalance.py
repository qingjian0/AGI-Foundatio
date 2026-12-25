"""Plan deterministic token quotas from an acquisition audit.

This utility performs arithmetic only. It does not approve, filter, or rewrite corpus data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import tempfile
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
        raise TypeError(f"category {name!r} requires integer actual_tokens or actual_tokens_with_eos")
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
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int)):
        raise TypeError("target_training_tokens must be an integer")
    if budget is not None and budget <= 0:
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




def _validate_selection_quotas(quotas: dict[str, int], seed: int) -> None:
    if not quotas:
        raise ValueError("quotas must be a non-empty mapping")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    for category, quota in quotas.items():
        if not isinstance(category, str) or not category:
            raise ValueError("quota category names must be non-empty strings")
        if isinstance(quota, bool) or not isinstance(quota, int) or quota < 0:
            raise ValueError(f"quota for {category!r} must be a non-negative integer")


def select_documents_to_files(
    index_path: Path,
    quotas: dict[str, int],
    seed: int,
    selection_output_path: Path,
    selection_report_path: Path,
    audit_sha256: str = "",
) -> dict[str, Any]:
    """Select whole train documents with disk-backed SQLite sorting and bounded Python memory.

    The JSONL index is scanned once for validation/insertion into a temporary SQLite
    database. Candidate rows are then traversed in deterministic priority order. The
    command-line path writes selected documents incrementally rather than building a
    corpus-sized Python list.
    """
    _validate_selection_quotas(quotas, seed)
    index_path = Path(index_path)
    selected_path = Path(selection_output_path)
    report_path = Path(selection_report_path)
    if selected_path.resolve() == report_path.resolve():
        raise ValueError("selection output and report paths must be different")

    selected_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    input_digest = hashlib.sha256()
    with index_path.open("rb") as digest_handle:
        for chunk in iter(lambda: digest_handle.read(1024 * 1024), b""):
            input_digest.update(chunk)
    input_sha256 = input_digest.hexdigest()

    temp_selected: Path | None = None
    temp_report: Path | None = None
    with tempfile.TemporaryDirectory(prefix="agi100m-mixture-selection-") as temp_dir:
        database_path = Path(temp_dir) / "candidates.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-8192")
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute(
                """
                CREATE TABLE candidates (
                    category TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    record_key TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    token_count INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )

            batch: list[tuple[str, str, str, int, int, str]] = []
            with index_path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"{index_path}:{line_number} contains invalid JSON"
                        ) from exc
                    if not isinstance(row, dict):
                        raise TypeError(f"{index_path}:{line_number} must be a JSON object")
                    if row.get("split") != "train":
                        raise ValueError(f"{index_path}:{line_number} is not split=train")
                    category = row.get("primary_category")
                    if not isinstance(category, str) or category not in quotas:
                        raise ValueError(
                            f"{index_path}:{line_number} has missing or unknown primary_category"
                        )
                    start, end = row.get("token_start"), row.get("token_end_exclusive")
                    if (
                        isinstance(start, bool)
                        or not isinstance(start, int)
                        or isinstance(end, bool)
                        or not isinstance(end, int)
                        or start < 0
                        or end <= start
                    ):
                        raise ValueError(f"{index_path}:{line_number} has invalid token span")
                    token_count = end - start
                    identity_value = (
                        row.get("content_sha256")
                        or row.get("record_id")
                        or row.get("document_index")
                    )
                    if (
                        isinstance(identity_value, bool)
                        or not isinstance(identity_value, (str, int))
                        or not str(identity_value)
                    ):
                        raise ValueError(
                            f"{index_path}:{line_number} requires a stable document identity"
                        )
                    identity = str(identity_value)
                    source_id = row.get("source_id")
                    if not isinstance(source_id, str) or not source_id.strip():
                        raise ValueError(
                            f"{index_path}:{line_number} requires a traceable source_id"
                        )
                    license_status = row.get("license_review_status")
                    if license_status != "verified":
                        raise ValueError(
                            f"{index_path}:{line_number} source {source_id!r} has "
                            f"license_review_status={license_status!r}; only verified sources "
                            "may enter a training selection"
                        )
                    priority = hashlib.sha256(
                        f"{seed}:{category}:{identity}".encode()
                    ).hexdigest()
                    record_key = str(row.get("record_id", ""))
                    batch.append(
                        (
                            category,
                            priority,
                            record_key,
                            line_number,
                            token_count,
                            json.dumps(row, ensure_ascii=False, separators=(",", ":")),
                        )
                    )
                    if len(batch) >= 500:
                        connection.executemany(
                            "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)", batch
                        )
                        batch.clear()

            if batch:
                connection.executemany(
                    "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)", batch
                )
            connection.execute(
                "CREATE INDEX candidate_order "
                "ON candidates(category, priority, record_key, ordinal)"
            )
            connection.commit()

            category_report: dict[str, dict[str, int]] = {
                category: {
                    "quota_tokens": quota,
                    "selected_documents": 0,
                    "selected_tokens": 0,
                    "unfilled_tokens": quota,
                }
                for category, quota in sorted(quotas.items())
            }
            selected_count = 0
            selection_digest = hashlib.sha256()

            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{selected_path.name}.", suffix=".tmp",
                dir=selected_path.parent, delete=False
            ) as output_handle:
                temp_selected = Path(output_handle.name)
                cursor = connection.execute(
                    """
                    SELECT category, priority, token_count, payload
                    FROM candidates
                    ORDER BY category, priority, record_key, ordinal
                    """
                )
                for category, priority, token_count, payload in cursor:
                    category_stats = category_report[category]
                    used = category_stats["selected_tokens"]
                    if used + token_count > category_stats["quota_tokens"]:
                        continue
                    row = json.loads(payload)
                    row["selection_seed"] = seed
                    row["selection_priority_sha256"] = priority
                    row["selected_token_count"] = token_count
                    rendered = (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                    ).encode("utf-8")
                    output_handle.write(rendered)
                    selection_digest.update(rendered)
                    category_stats["selected_documents"] += 1
                    category_stats["selected_tokens"] += token_count
                    category_stats["unfilled_tokens"] -= token_count
                    selected_count += 1
                output_handle.flush()
                os.fsync(output_handle.fileno())

            total_quota = sum(quotas.values())
            total_selected = sum(
                item["selected_tokens"] for item in category_report.values()
            )
            report = {
                "schema_version": "agi100m-document-selection-v2",
                "status": "document_selection_manifest_only_not_training_approval",
                "input_document_index": str(index_path),
                "input_document_index_sha256": input_sha256,
                "audit_sha256": audit_sha256 or None,
                "seed": seed,
                "target_training_tokens": total_quota,
                "selected_documents": selected_count,
                "selected_tokens": total_selected,
                "selected_manifest_sha256": selection_digest.hexdigest(),
                "overall_budget_coverage": (
                    round(total_selected / total_quota, 8) if total_quota else 0.0
                ),
                "categories": category_report,
                "selection_engine": {
                    "type": "sqlite_external_sort",
                    "candidate_batch_rows": 500,
                    "python_candidate_list": False,
                },
                "limitations": [
                    "Selects whole documents only; no document is truncated to fit a quota.",
                    "Requires stable primary_category labels and a train-only document index; human-audit classifier quality separately.",
                    "Does not validate source rights, privacy, semantic quality, or benchmark contamination.",
                    "Does not materialize token tensors or modify source shards.",
                ],
            }

            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix=f".{report_path.name}.",
                suffix=".tmp", dir=report_path.parent, delete=False
            ) as report_handle:
                temp_report = Path(report_handle.name)
                report_handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                report_handle.flush()
                os.fsync(report_handle.fileno())

            os.replace(temp_selected, selected_path)
            temp_selected = None
            os.replace(temp_report, report_path)
            temp_report = None
            return report
        finally:
            connection.close()
            for temporary_path in (temp_selected, temp_report):
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)


def select_documents(
    index_path: Path, quotas: dict[str, int], seed: int, audit_sha256: str = ""
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compatibility wrapper for small callers; production CLI uses disk-backed streaming."""
    with tempfile.TemporaryDirectory(prefix="agi100m-selection-wrapper-") as temp_dir:
        selected_path = Path(temp_dir) / "selected.jsonl"
        report_path = Path(temp_dir) / "report.json"
        report = select_documents_to_files(
            index_path, quotas, seed, selected_path, report_path, audit_sha256
        )
        with selected_path.open("r", encoding="utf-8") as handle:
            selected = [json.loads(line) for line in handle if line.strip()]
    return selected, report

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
        selection_report = select_documents_to_files(
            args.document_index,
            {name: item["target_tokens"] for name, item in report["categories"].items()},
            args.seed,
            args.selection_output,
            args.selection_report,
            hashlib.sha256(args.input.read_bytes()).hexdigest(),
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
