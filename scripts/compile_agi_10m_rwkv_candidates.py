"""Compile and smoke-test selected RWKV-inspired family candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agi_ai.rwkv_family import RWKVFamilyModel, UnsupportedRWKVCandidateError

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"
REPORT_PATH = ROOT / "reports/agi-10m-rwkv-compiler-v1.json"


def _smoke(model: RWKVFamilyModel) -> dict[str, Any]:
    model.train()
    tokens = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
    logits = model(tokens)
    if logits.shape != (2, 3, 256) or not torch.isfinite(logits).all():
        raise RuntimeError("RWKV forward smoke test failed")
    loss = logits.float().square().mean()
    loss.backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or any(p.grad is None for p in parameters):
        raise RuntimeError("missing RWKV gradients")
    if any(not torch.isfinite(p.grad).all() for p in parameters):
        raise RuntimeError("non-finite RWKV gradients")

    model.eval()
    with torch.no_grad():
        full = model(torch.tensor([[11, 12, 13, 14]], dtype=torch.long))
        left, state = model(torch.tensor([[11, 12]], dtype=torch.long), return_state=True)
        right = model(torch.tensor([[13, 14]], dtype=torch.long), state)
        changed = model(torch.tensor([[11, 12, 99, 98]], dtype=torch.long))
    stream_equivalent = torch.allclose(
        full, torch.cat((left, right), dim=1), atol=1e-6, rtol=1e-6
    )
    causal = torch.allclose(full[:, :2], changed[:, :2], atol=1e-5, rtol=1e-5)
    if not stream_equivalent or not causal:
        raise RuntimeError("RWKV streaming or causal-prefix smoke test failed")
    return {
        "forward_shape": list(logits.shape),
        "finite_outputs": True,
        "gradient_tensors_present": len(parameters),
        "finite_gradients": True,
        "streaming_equivalent": stream_equivalent,
        "causal_prefix_invariant": causal,
        "smoke_loss": float(loss.detach()),
    }


def build_report(candidate_ids: list[str], smoke: bool) -> dict[str, Any]:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    candidates = {
        row["candidate_id"]: row
        for row in registry["candidates"]
        if row["family"] == "rwkv"
    }
    results = []
    for candidate_id in candidate_ids:
        candidate = candidates.get(candidate_id)
        if candidate is None:
            results.append({"candidate_id": candidate_id, "status": "not_found_or_wrong_family"})
            continue
        try:
            model = RWKVFamilyModel(candidate)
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
        except UnsupportedRWKVCandidateError as error:
            results.append({
                "candidate_id": candidate_id,
                "status": "unsupported_mechanism",
                "reason": str(error),
            })
    compiled = sum(
        row["status"] in {"instantiated", "instantiated_runtime_smoke_passed"}
        for row in results
    )
    passed = sum(row["status"] == "instantiated_runtime_smoke_passed" for row in results)
    return {
        "report_version": "agi-10m-rwkv-compiler-v1",
        "torch_version": torch.__version__,
        "candidate_ids_requested": candidate_ids,
        "candidate_count_requested": len(candidate_ids),
        "candidate_variants_compiled_and_instantiated": compiled,
        "candidate_runtime_smoke_passed": passed,
        "candidate_training_runs": 0,
        "compiler_semantics": {
            "time_mix": "token-shift plus input-conditioned row-wise WKV decay",
            "channel_mix": "squared-ReLU channel MLP",
            "matrix_state": True,
            "exact_rwkv_4_5_6_7_reproduction": False,
            "unsupported_mechanisms_are_rejected": True,
        },
        "results": results,
        "status": "passed" if compiled == len(candidate_ids) and passed == len(candidate_ids) else "partial_or_failed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-ids", nargs="+", default=["F10-RWKV-003"])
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
        raise SystemExit("RWKV candidate compilation/smoke gate failed")


if __name__ == "__main__":
    main()
