"""Instantiate F0/F1/F2 and audit their actual joint 129,600-parameter budget.

F1/F2 have an integrated joint forward/generation path. This audit verifies
parameter inventory only; it does not train the variants or claim retrieval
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
from agi_ai.fact_slot_fusion import FactSlotFusionModel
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
        fusion_model = (
            FactSlotFusionModel(language_model, variant=variant)
            if config["fact_slot"] else None
        )
        fact_slot = fusion_model.retriever if fusion_model is not None else None
        fact_slot_parameters = _count(fact_slot) if fact_slot is not None else 0
        pointer_copy_parameters = 0  # deterministic byte-span gather has no weights
        total = language_parameters + fact_slot_parameters + pointer_copy_parameters
        joint_model_parameters = _count(fusion_model) if fusion_model is not None else language_parameters
        formula = int(compiled["compiled_graph"]["parameter_count"]) + fact_slot_parameters
        if total != formula or joint_model_parameters != total:
            raise AssertionError(
                f"{variant}: component sum {total}, joint model {joint_model_parameters}, formula {formula}"
            )
        results[variant] = {
            "candidate_base": "HIE-005",
            "language_width": config["width"],
            "language_parameters": language_parameters,
            "fact_slot_parameters": fact_slot_parameters,
            "pointer_copy_parameters": pointer_copy_parameters,
            "total_trainable_parameters": total,
            "joint_model_trainable_parameters": joint_model_parameters,
            "parameter_delta_from_target": total - TARGET_PARAMETERS,
            "parameter_delta_pct": round(100 * (total - TARGET_PARAMETERS) / TARGET_PARAMETERS, 4),
            "within_target_tolerance": LOWER <= total <= UPPER,
            "fact_slot_enabled": config["fact_slot"],
            "pointer_copy_enabled": config["pointer_copy"],
        }
        del fusion_model, language_model, fact_slot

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
            "F1": "Joint forward path integrated; retrieved context injected before causal core; joint loss/gradient tests and autoregressive generation API implemented; end-to-end training pending",
            "F2": "F1 joint path plus deterministic selected-source-byte pointer-copy generation and indexed output protocol; end-to-end training pending",
        },
        "claim_boundary": (
            "Actual parameter inventory and integration-status evidence only. No trained retrieval accuracy, "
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
