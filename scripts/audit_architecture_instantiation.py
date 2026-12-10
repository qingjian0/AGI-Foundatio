from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from agi_ai.architecture_modules import instantiate_candidate

try:
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates
    from scripts.generate_architecture_candidates_v2 import generate_candidates_v2
except ModuleNotFoundError:  # Direct script execution places scripts/ on sys.path.
    from compile_architecture_candidates import compile_portfolio
    from generate_architecture_candidates import generate_candidates
    from generate_architecture_candidates_v2 import generate_candidates_v2


def run_audit(catalog: str = "v1") -> dict:
    torch.set_num_threads(1)
    if catalog not in {"v1", "v2"}:
        raise ValueError(f"unsupported catalog: {catalog}")
    candidates = generate_candidates_v2() if catalog == "v2" else generate_candidates()
    compiled = compile_portfolio(candidates)
    rows = []
    family_counts: Counter[str] = Counter()
    for index, item in enumerate(compiled):
        torch.manual_seed(20261210 + index)
        model = instantiate_candidate(item)
        actual = model.trainable_parameter_count()
        expected = int(item["compiled_graph"]["parameter_count"])
        if actual != expected:
            raise AssertionError(f'{item["candidate_id"]}: actual {actual} != formula {expected}')
        inputs = torch.randint(0, 256, (2, 8), dtype=torch.long)
        logits = model(inputs)
        if tuple(logits.shape) != (2, 8, 256) or not torch.isfinite(logits).all():
            raise AssertionError(f'{item["candidate_id"]}: invalid forward output')
        logits.float().square().mean().backward()
        trainable = [p for p in model.parameters() if p.requires_grad]
        missing = [i for i,p in enumerate(trainable) if p.grad is None]
        nonfinite = sum(1 for p in trainable if p.grad is not None and not torch.isfinite(p.grad).all())
        if missing or nonfinite:
            raise AssertionError(f'{item["candidate_id"]}: missing_grad={missing}, nonfinite_grad_tensors={nonfinite}')
        family_counts[item["family"]] += 1
        rows.append({
            "candidate_id": item["candidate_id"],
            "family": item["family"],
            "width": model.width,
            "formula_parameters": expected,
            "instantiated_parameters": actual,
            "parameter_delta": actual - expected,
            "trainable_tensors": len(trainable),
            "gradient_tensors": len(trainable) - len(missing),
            "forward_shape": list(logits.shape),
            "external_memory_slots": int(model.external_memory.shape[0]),
            "retrieval_index_buffer_elements": int(model.retrieval_index.numel()),
            "status": "instantiated_forward_backward_pass",
        })
        del model, logits
    deltas = [row["parameter_delta"] for row in rows]
    return {
        "schema_version": "g0-instantiation-audit-v1",
        "catalog": catalog,
        "candidate_count": len(rows),
        "family_counts": dict(sorted(family_counts.items())),
        "exact_parameter_matches": sum(delta == 0 for delta in deltas),
        "parameter_delta_min": min(deltas),
        "parameter_delta_max": max(deltas),
        "all_forward_passes_valid": True,
        "all_gradients_finite_and_present": True,
        "models": rows,
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", choices=("v1", "v2"), default="v1")
    parser.add_argument("--output", type=Path, default=Path("artifacts/architecture_search/instantiation-audit.json"))
    args = parser.parse_args()
    report = run_audit(args.catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "models"}, indent=2))

if __name__ == "__main__":
    main()
