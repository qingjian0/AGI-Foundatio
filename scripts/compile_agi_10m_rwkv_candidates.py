"""Compile and smoke-test selected RWKV-inspired family candidates."""
from __future__ import annotations

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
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
        full, torch.cat((left, right), dim=1), atol=2e-5, rtol=2e-5
    )
    causal = torch.allclose(full[:, :2], changed[:, :2], atol=1e-5, rtol=1e-5)
    stream_max_abs_error = float((full - torch.cat((left, right), dim=1)).abs().max())
    causal_max_abs_error = float((full[:, :2] - changed[:, :2]).abs().max())
    if not stream_equivalent or not causal:
        raise RuntimeError(
            "RWKV sequence invariant failed: "
            f"streaming_equivalent={stream_equivalent}, "
            f"stream_max_abs_error={stream_max_abs_error:.9g}, "
            f"causal_prefix_invariant={causal}, "
            f"causal_max_abs_error={causal_max_abs_error:.9g}"
        )
    return {
        "forward_shape": list(logits.shape),
        "finite_outputs": True,
        "gradient_tensors_present": len(parameters),
        "finite_gradients": True,
        "streaming_equivalent": stream_equivalent,
        "causal_prefix_invariant": causal,
        "smoke_loss": float(loss.detach()),
    }


def _benchmark(
    model: RWKVFamilyModel,
    *,
    batch_size: int = 1,
    sequence_length: int = 24,
    iterations: int = 2,
) -> dict[str, Any]:
    """Measure CPU throughput and process-wide peak RSS (not model-only RSS)."""
    tokens = torch.arange(batch_size * sequence_length, dtype=torch.long).view(
        batch_size, sequence_length
    ).remainder(256)
    model.eval()
    with torch.no_grad():
        model(tokens)
        started = perf_counter()
        for _ in range(iterations):
            model(tokens)
        elapsed = perf_counter() - started
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = int(peak_rss * (1024 if sys.platform.startswith("linux") else 1))
    total_tokens = batch_size * sequence_length * iterations
    manifest = model.parameter_manifest()
    return {
        "device": "cpu",
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "iterations": iterations,
        "elapsed_seconds": elapsed,
        "tokens_per_second": total_tokens / max(elapsed, 1e-9),
        "process_peak_rss_bytes": peak_rss_bytes,
        "rss_measurement_scope": "process-wide high-water mark; includes interpreter and model",
        "state_bytes_per_sequence_float32": manifest["state_bytes_per_sequence_float32"],
    }


def build_report(candidate_ids: list[str], smoke: bool, benchmark: bool = False) -> dict[str, Any]:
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
            if benchmark:
                row["cpu_benchmark"] = _benchmark(model)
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
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark and not args.smoke:
        parser.error("--benchmark requires --smoke")
    report = build_report(args.candidate_ids, args.smoke, args.benchmark)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_count_requested": report["candidate_count_requested"],
        "candidate_variants_compiled_and_instantiated": report["candidate_variants_compiled_and_instantiated"],
        "candidate_runtime_smoke_passed": report["candidate_runtime_smoke_passed"],
        "candidate_training_runs": report["candidate_training_runs"],
        "status": report["status"],
        "cpu_benchmark": next(
            (row.get("cpu_benchmark") for row in report["results"] if row.get("cpu_benchmark")),
            None,
        ),
        "report_path": REPORT_PATH.relative_to(ROOT).as_posix(),
    }, ensure_ascii=False, indent=2))
    if report["status"] != "passed":
        raise SystemExit("RWKV candidate compilation/smoke gate failed")


if __name__ == "__main__":
    main()
