"""Compile and smoke-test selected causal linear-attention candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agi_ai.linear_attention_family import (
    LinearAttentionFamilyModel,
    UnsupportedLinearAttentionCandidateError,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json"
REPORT_PATH = ROOT / "reports/agi-10m-linear-attention-compiler-v1.json"


def _smoke(model: LinearAttentionFamilyModel) -> dict[str, Any]:
    model.train()
    tokens = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
    logits = model(tokens)
    if logits.shape != (2, 3, 256) or not torch.isfinite(logits).all():
        raise RuntimeError("linear-attention forward smoke test failed")
    loss = logits.float().square().mean()
    loss.backward()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or any(p.grad is None for p in parameters):
        raise RuntimeError("missing linear-attention gradients")
    if any(not torch.isfinite(p.grad).all() for p in parameters):
        raise RuntimeError("non-finite linear-attention gradients")

    model.eval()
    sequence = torch.tensor([[11, 12, 13, 14]], dtype=torch.long)
    changed_suffix = torch.tensor([[11, 12, 99, 98]], dtype=torch.long)
    with torch.no_grad():
        full, _full_state = model(sequence, return_state=True)
        left, state = model(sequence[:, :2], return_state=True)
        right, _chunked_state = model(sequence[:, 2:], state, return_state=True)
        changed = model(changed_suffix)
        reset = model(sequence, model.initial_state(batch_size=1))
        batch_tokens = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.long)
        batched = model(batch_tokens)
        first = model(batch_tokens[:1])
        second = model(batch_tokens[1:])
        long_tokens = torch.arange(64, dtype=torch.long).remainder(256).unsqueeze(0)
        long_logits, long_state = model(long_tokens, return_state=True)

    stream_equivalent = torch.allclose(
        full, torch.cat((left, right), dim=1), atol=1e-5, rtol=1e-5
    )
    causal = torch.allclose(full[:, :2], changed[:, :2], atol=1e-5, rtol=1e-5)
    reset_equivalent = torch.allclose(full, reset, atol=1e-6, rtol=1e-6)
    batch_isolated = torch.allclose(batched[:1], first, atol=1e-5, rtol=1e-5) and torch.allclose(
        batched[1:], second, atol=1e-5, rtol=1e-5
    )
    finite_long_state = torch.isfinite(long_logits).all() and all(
        torch.isfinite(layer.accumulator).all()
        and torch.isfinite(layer.normalizer).all()
        for layer in long_state.layers
    )
    if not all((stream_equivalent, causal, reset_equivalent, batch_isolated, finite_long_state)):
        raise RuntimeError("linear-attention streaming, causality, reset, batch, or state gate failed")

    manifest = model.parameter_manifest()
    return {
        "forward_shape": list(logits.shape),
        "finite_outputs": True,
        "gradient_tensors_present": len(parameters),
        "finite_gradients": True,
        "chunked_stream_equivalence": stream_equivalent,
        "causal_prefix_invariance": causal,
        "state_reset_equivalence": reset_equivalent,
        "batch_isolation": batch_isolated,
        "long_sequence_finite_state": bool(finite_long_state),
        "state_elements_per_sequence": manifest["runtime_state_elements_per_sequence"],
        "state_bytes_per_sequence_float32": manifest["runtime_state_bytes_per_sequence_float32"],
        "smoke_loss": float(loss.detach()),
    }


def build_report(candidate_ids: list[str], smoke: bool) -> dict[str, Any]:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    candidates = {
        row["candidate_id"]: row
        for row in registry["candidates"]
        if row["family"] == "linear_attention"
    }
    results = []
    for candidate_id in candidate_ids:
        candidate = candidates.get(candidate_id)
        if candidate is None:
            results.append({"candidate_id": candidate_id, "status": "not_found_or_wrong_family"})
            continue
        try:
            model = LinearAttentionFamilyModel(candidate)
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
        except UnsupportedLinearAttentionCandidateError as error:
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
        "report_version": "agi-10m-linear-attention-compiler-v1",
        "torch_version": torch.__version__,
        "candidate_ids_requested": candidate_ids,
        "candidate_count_requested": len(candidate_ids),
        "candidate_variants_compiled_and_instantiated": compiled,
        "candidate_runtime_smoke_passed": passed,
        "candidate_training_runs": 0,
        "compiler_semantics": {
            "kernel_map": "elu_plus_one",
            "recurrent_update": "additive_accumulator",
            "position": "none",
            "causal_scan": "sequential_recurrent_key_value_and_normalizer",
            "exact_retnet_gla_deltanet_reproduction": False,
            "unsupported_mechanisms_are_rejected": True,
        },
        "results": results,
        "status": "passed" if compiled == len(candidate_ids) and passed == len(candidate_ids) else "partial_or_failed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-ids", nargs="+", default=["F10-LIN-019"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = build_report(args.candidate_ids, args.smoke)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "candidate_count_requested": report["candidate_count_requested"],
        "candidate_variants_compiled_and_instantiated": report["candidate_variants_compiled_and_instantiated"],
        "candidate_runtime_smoke_passed": report["candidate_runtime_smoke_passed"],
        "candidate_training_runs": report["candidate_training_runs"],
        "status": report["status"],
        "report_path": REPORT_PATH.relative_to(ROOT).as_posix(),
    }, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit("linear-attention candidate compilation/smoke gate failed")


if __name__ == "__main__":
    main()
