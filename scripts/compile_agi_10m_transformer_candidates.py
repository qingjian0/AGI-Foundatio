"""Compile, instantiate, and smoke-test selected family-native Transformer candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agi_ai.transformer_family import (
    TransformerFamilyModel,
    UnsupportedCandidateError,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"
REPORT_PATH = ROOT / "reports/agi-10m-transformer-compiler-v1.json"


def _run_smoke_test(model: TransformerFamilyModel) -> dict[str, Any]:
    model.train()
    input_ids = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
    logits = model(input_ids)
    if logits.shape != (2, 3, 256) or not torch.isfinite(logits).all():
        raise RuntimeError("forward smoke test failed")
    loss = logits.float().square().mean()
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable or any(parameter.grad is None for parameter in trainable):
        raise RuntimeError("one or more trainable parameters have no gradient")
    if any(not torch.isfinite(parameter.grad).all() for parameter in trainable):
        raise RuntimeError("one or more trainable gradients are non-finite")

    model.eval()
    with torch.no_grad():
        left = model(torch.tensor([[11, 12, 13]], dtype=torch.long))
        changed_future = model(torch.tensor([[11, 12, 99]], dtype=torch.long))
    causal = torch.allclose(left[:, :2], changed_future[:, :2], atol=1e-5, rtol=1e-5)
    if not causal:
        raise RuntimeError("causal mask smoke test failed")

    return {
        "forward_shape": list(logits.shape),
        "finite_outputs": True,
        "gradient_tensors_present": len(trainable),
        "finite_gradients": True,
        "causal_prefix_invariant": causal,
        "smoke_loss": float(loss.detach()),
    }


def build_report(candidate_ids: list[str], *, smoke: bool) -> dict[str, Any]:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    candidates = {
        row["candidate_id"]: row
        for row in registry["candidates"]
        if row["family"] == "transformer"
    }
    results = []
    for candidate_id in candidate_ids:
        candidate = candidates.get(candidate_id)
        if candidate is None:
            results.append({
                "candidate_id": candidate_id,
                "status": "not_found_or_wrong_family",
            })
            continue
        try:
            model = TransformerFamilyModel(candidate)
            manifest = model.parameter_manifest()
            row: dict[str, Any] = {
                "candidate_id": candidate_id,
                "status": "instantiated",
                "factors": candidate["factors"],
                "compiler": "transformer_full_mha_rope_v1",
                "parameter_formula_matches_pytorch": (
                    manifest["trainable_parameters"]
                    == manifest["solution"]["trainable_parameters_formula"]
                ),
                "parameter_manifest": manifest,
                "training_status": "not_run",
            }
            if smoke:
                row["runtime_smoke"] = _run_smoke_test(model)
                row["status"] = "instantiated_runtime_smoke_passed"
            results.append(row)
        except UnsupportedCandidateError as error:
            results.append({
                "candidate_id": candidate_id,
                "status": "unsupported_mechanism",
                "reason": str(error),
            })

    compiled = sum(
        row["status"] in {"instantiated", "instantiated_runtime_smoke_passed"}
        for row in results
    )
    smoke_passed = sum(row["status"] == "instantiated_runtime_smoke_passed" for row in results)
    return {
        "report_version": "agi-10m-transformer-compiler-v1",
        "torch_version": torch.__version__,
        "candidate_ids_requested": candidate_ids,
        "candidate_count_requested": len(candidate_ids),
        "candidate_variants_compiled_and_instantiated": compiled,
        "candidate_runtime_smoke_passed": smoke_passed,
        "candidate_training_runs": 0,
        "compiler_semantics": {
            "supported_attention": ["full_mha"],
            "supported_position": ["rope"],
            "supported_norm": ["layernorm", "rmsnorm"],
            "unsupported_mechanisms_are_rejected": True,
        },
        "results": results,
        "status": (
            "passed"
            if compiled == len(candidate_ids) and smoke_passed == len(candidate_ids)
            else "partial_or_failed"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-ids",
        nargs="+",
        default=["F10-TRF-026"],
        help="Family-native Transformer candidate IDs to compile.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run forward/backward/causal checks.")
    args = parser.parse_args()
    report = build_report(args.candidate_ids, smoke=args.smoke)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "candidate_count_requested": report["candidate_count_requested"],
        "candidate_variants_compiled_and_instantiated": (
            report["candidate_variants_compiled_and_instantiated"]
        ),
        "candidate_runtime_smoke_passed": report["candidate_runtime_smoke_passed"],
        "candidate_training_runs": report["candidate_training_runs"],
        "status": report["status"],
        "report_path": REPORT_PATH.relative_to(ROOT).as_posix(),
    }, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit("Transformer candidate compilation/smoke gate failed")


if __name__ == "__main__":
    main()
