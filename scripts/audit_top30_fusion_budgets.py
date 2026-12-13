"""Instantiate F0/F1/F2 components and audit the 129,600-parameter budget.

This is a component-level feasibility audit. F1/F2 are not yet wired into the
language-model forward pass and this script does not claim learned retrieval
or copy accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agi_ai.architecture_modules import instantiate_candidate
from agi_ai.fact_slot_retriever import FactSlotRetriever
from scripts.compile_architecture_candidates import compile_candidate
from scripts.generate_architecture_candidates import generate_candidates

TARGET_PARAMETERS = 129_600
TOLERANCE = 0.05
LOWER = int(TARGET_PARAMETERS * (1 - TOLERANCE))
UPPER = int(TARGET_PARAMETERS * (1 + TOLERANCE))
VARIANTS = {
    "F0": {"width": 92, "fact_slot": False, "pointer_copy": False},
    "F1": {"width": 80, "fact_slot": True, "pointer_copy": False},
    "F2": {"width": 80, "fact_slot": True, "pointer_copy": True},
}


def _count(module: Any) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def audit_fusion_budgets() -> dict[str, Any]:
    candidate = next(
        row for row in generate_candidates()
        if row["candidate_id"] == "HIE-005"
    )
    results = {}
    for variant, config in VARIANTS.items():
        compiled = compile_candidate(candidate, width_override=config["width"])
        language_model = instantiate_candidate(compiled)
        language_parameters = _count(language_model)
        fact_slot = FactSlotRetriever() if config["fact_slot"] else None
        fact_slot_parameters = _count(fact_slot) if fact_slot is not None else 0
        pointer_copy_parameters = 0  # deterministic byte-span gather has no weights
        total = language_parameters + fact_slot_parameters + pointer_copy_parameters
        formula = int(compiled["compiled_graph"]["parameter_count"]) + fact_slot_parameters
        if total != formula:
            raise AssertionError(
                f"{variant}: actual parameter count {total} != formula {formula}"
            )
        results[variant] = {
            "candidate_base": "HIE-005",
            "language_width": config["width"],
            "language_parameters": language_parameters,
            "fact_slot_parameters": fact_slot_parameters,
            "pointer_copy_parameters": pointer_copy_parameters,
            "total_trainable_parameters": total,
            "parameter_delta_from_target": total - TARGET_PARAMETERS,
            "parameter_delta_pct": round(100 * (total - TARGET_PARAMETERS) / TARGET_PARAMETERS, 4),
            "within_target_tolerance": LOWER <= total <= UPPER,
            "fact_slot_enabled": config["fact_slot"],
            "pointer_copy_enabled": config["pointer_copy"],
        }
        del language_model, fact_slot

    f0 = results["F0"]["total_trainable_parameters"]
    for variant in ("F1", "F2"):
        delta_pct = abs(results[variant]["total_trainable_parameters"] - f0) / f0
        results[variant]["paired_delta_vs_F0_pct"] = round(100 * delta_pct, 4)
        results[variant]["paired_within_5pct_of_F0"] = delta_pct <= 0.05

    all_in_band = all(row["within_target_tolerance"] for row in results.values())
    paired = all(results[name]["paired_within_5pct_of_F0"] for name in ("F1", "F2"))
    return {
        "schema_version": "top30-fusion-budget-audit-v1",
        "status": "PASS" if all_in_band and paired else "FAIL",
        "parameter_target": TARGET_PARAMETERS,
        "tolerance_pct": TOLERANCE * 100,
        "allowed_range": [LOWER, UPPER],
        "all_variants_within_target_band": all_in_band,
        "F1_F2_within_5pct_of_F0": paired,
        "variant_results": results,
        "implementation_status": {
            "F0": "HIE-005 baseline instantiated",
            "F1": "HIE-005-width-80 plus FactSlotRetriever component instantiated; forward integration pending",
            "F2": "F1 plus deterministic source-byte pointer copy; language-model integration and training pending",
        },
        "claim_boundary": (
            "Parameter and component-instantiation evidence only. No retrieval accuracy, "
            "language capability, or architecture promotion is claimed."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/top30/fusion-budget-audit-v1.json"))
    args = parser.parse_args()
    result = audit_fusion_budgets()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "target": result["parameter_target"],
        "allowed_range": result["allowed_range"],
        "variants": {
            key: value["total_trainable_parameters"]
            for key, value in result["variant_results"].items()
        },
        "output": str(args.output),
    }, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
