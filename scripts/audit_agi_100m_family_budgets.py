"""Audit matched 100M family-reference parameter budgets using Meta Device modules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from collections.abc import Callable

import torch

from agi_ai.linear_attention_family import LinearAttentionFamilyModel
from agi_ai.rwkv_family import RWKVFamilyModel
from agi_ai.ssm_family import DiagonalSSMFamilyModel
from agi_ai.transformer_family import TransformerFamilyModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = (
    ROOT / "experiments/architecture-search/agi-100m-matched-family-reference-v1.json"
)
DEFAULT_REPORT = ROOT / "reports/agi-100m-family-budget-audit-v1.json"

FACTORIES: dict[str, Callable[[dict[str, Any]], torch.nn.Module]] = {
    "transformer": TransformerFamilyModel,
    "state_space": DiagonalSSMFamilyModel,
    "rwkv": RWKVFamilyModel,
    "linear_attention": LinearAttentionFamilyModel,
}


def build_report(plan_path: Path = DEFAULT_PLAN) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for specification in plan["candidates"]:
        candidate_id = specification["candidate_id"]
        family = specification["family"]
        if candidate_id in seen_ids:
            raise ValueError(f"duplicate candidate ID: {candidate_id}")
        seen_ids.add(candidate_id)
        factory = FACTORIES.get(family)
        if factory is None:
            raise ValueError(f"no model factory registered for family {family!r}")

        candidate = {
            "candidate_id": candidate_id,
            "family": family,
            "parameter_target": int(specification["parameter_target"]),
            "parameter_tolerance_pct": float(
                specification["parameter_tolerance_pct"]
            ),
            "factors": specification["factors"],
        }
        with torch.device("meta"):
            model = factory(candidate)

        actual = int(model.count_parameters())  # type: ignore[attr-defined]
        solution = model.solution  # type: ignore[attr-defined]
        formula = int(solution.trainable_parameters_formula)
        target = candidate["parameter_target"]
        error_pct = abs(actual - target) * 100.0 / target
        expected = int(specification["expected"]["trainable_parameters"])
        tolerance = candidate["parameter_tolerance_pct"]

        if formula != actual:
            raise AssertionError(
                f"{candidate_id}: formula={formula:,}, instantiated={actual:,}"
            )
        if actual != expected:
            raise AssertionError(
                f"{candidate_id}: expected={expected:,}, instantiated={actual:,}"
            )
        if error_pct > tolerance:
            raise AssertionError(
                f"{candidate_id}: {error_pct:.6f}% exceeds {tolerance:.3f}%"
            )

        results.append({
            "candidate_id": candidate_id,
            "family": family,
            "target_parameters": target,
            "formula_parameters": formula,
            "meta_instantiated_parameters": actual,
            "relative_error_pct": error_pct,
            "within_tolerance": True,
            "solution": solution.to_dict(),
            "device": "meta",
            "runtime_forward_backward_tested": False,
            "training_runs": 0,
        })

    if len(results) != len(plan["candidates"]):
        raise AssertionError("not all candidate specifications were audited")

    return {
        "schema_version": "agi-100m-family-budget-audit-v1",
        "status": "passed",
        "parameter_target": int(plan["target_trainable_parameters"]),
        "candidate_count": len(results),
        "formula_equals_meta_instantiation": all(
            row["formula_parameters"] == row["meta_instantiated_parameters"]
            for row in results
        ),
        "runtime_or_training_claim": "none; Meta Device parameter-budget audit only",
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    report = build_report(args.plan)
    if args.check:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps({
        "status": report["status"],
        "candidate_count": report["candidate_count"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
