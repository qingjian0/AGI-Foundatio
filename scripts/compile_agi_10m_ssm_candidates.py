"""Compile and smoke-test selected diagonal SSM family candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agi_ai.ssm_family import DiagonalSSMFamilyModel, UnsupportedSSMCandidateError

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"
REPORT_PATH = ROOT / "reports/agi-10m-ssm-compiler-v1.json"


def _smoke(model: DiagonalSSMFamilyModel) -> dict[str, Any]:
    model.train()
    tokens = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
    logits = model(tokens)
    if logits.shape != (2, 3, 256) or not torch.isfinite(logits).all():
        raise RuntimeError("SSM forward smoke test failed")
    loss = logits.float().square().mean()
    loss.backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or any(p.grad is None for p in parameters):
        raise RuntimeError("missing SSM gradients")
    if any(not torch.isfinite(p.grad).all() for p in parameters):
        raise RuntimeError("non-finite SSM gradients")
    model.eval()
    with torch.no_grad():
        a = model(torch.tensor([[11, 12, 13]], dtype=torch.long))
        b = model(torch.tensor([[11, 12, 99]], dtype=torch.long))
    causal = torch.allclose(a[:, :2], b[:, :2], atol=1e-5, rtol=1e-5)
    if not causal:
        raise RuntimeError("SSM causal-prefix invariance failed")
    return {
        "forward_shape": list(logits.shape),
        "finite_outputs": True,
        "gradient_tensors_present": len(parameters),
        "finite_gradients": True,
        "causal_prefix_invariant": causal,
        "smoke_loss": float(loss.detach()),
    }


def build_report(candidate_ids: list[str], smoke: bool) -> dict[str, Any]:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    candidates = {
        row["candidate_id"]: row
        for row in registry["candidates"]
        if row["family"] == "state_space"
    }
    results = []
    for candidate_id in candidate_ids:
        candidate = candidates.get(candidate_id)
        if candidate is None:
            results.append({"candidate_id": candidate_id, "status": "not_found_or_wrong_family"})
            continue
        try:
            model = DiagonalSSMFamilyModel(candidate)
            row: dict[str, Any] = {
                "candidate_id": candidate_id,
                "status": "instantiated",
                "factors": candidate["factors"],
                "parameter_manifest": model.parameter_manifest(),
                "training_status": "not_run",
            }
            if smoke:
                row["runtime_smoke"] = _smoke(model)
                row["status"] = "instantiated_runtime_smoke_passed"
            results.append(row)
        except UnsupportedSSMCandidateError as error:
            results.append({
                "candidate_id": candidate_id,
                "status": "unsupported_mechanism",
                "reason": str(error),
            })
    compiled = sum(r["status"] in {"instantiated", "instantiated_runtime_smoke_passed"} for r in results)
    passed = sum(r["status"] == "instantiated_runtime_smoke_passed" for r in results)
    return {
        "report_version": "agi-10m-ssm-compiler-v1",
        "torch_version": torch.__version__,
        "candidate_ids_requested": candidate_ids,
        "candidate_count_requested": len(candidate_ids),
        "candidate_variants_compiled_and_instantiated": compiled,
        "candidate_runtime_smoke_passed": passed,
        "candidate_training_runs": 0,
        "compiler_semantics": {
            "supported_variant": "s4_like diagonal recurrent reference",
            "supported_scan": "chunked_sequential",
            "supported_dt_parameterization": "fixed_dt",
            "exact_s4_s5_mamba_reproduction": False,
            "unsupported_mechanisms_are_rejected": True,
        },
        "results": results,
        "status": "passed" if compiled == len(candidate_ids) and passed == len(candidate_ids) else "partial_or_failed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-ids", nargs="+", default=["F10-SSM-001"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = build_report(args.candidate_ids, args.smoke)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_count_requested": report["candidate_count_requested"],
        "candidate_variants_compiled_and_instantiated": report["candidate_variants_compiled_and_instantiated"],
        "candidate_runtime_smoke_passed": report["candidate_runtime_smoke_passed"],
        "candidate_training_runs": report["candidate_training_runs"],
        "status": report["status"],
        "report_path": REPORT_PATH.relative_to(ROOT).as_posix(),
    }, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit("SSM candidate compilation/smoke gate failed")


if __name__ == "__main__":
    main()
