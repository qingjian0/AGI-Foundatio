"""Paired-prefix retention diagnostic on the actual ANC-Omega language model.

Measures numerical distinguishability under an identical suffix, not recall
accuracy. Random weights are a baseline only; a model candidate and its
exported state_dict may be supplied together for checkpoint evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agi_ai.anc_omega import ANCOmegaModel


def tiny_candidate():
    return {
        "family": "anc_omega",
        "factors": {
            "hidden_width": 16, "group_dim": 4, "feed_forward_width": 32,
            "depth": 2, "context": 4096, "contraction_bound": 0.95,
            "recurrent_update": "grouped_tanh_exact", "position": "recurrent_order",
        },
        "parameter_target": 7552,
        "parameter_tolerance_pct": 0,
    }


@torch.inference_mode()
def retention_curve(model, prefix, suffix, distances):
    if prefix.ndim != 2 or prefix.shape[0] != 2 or not prefix.shape[1]:
        raise ValueError("prefix must contain two nonempty rows")
    if suffix.ndim != 2 or suffix.shape[0] != 1:
        raise ValueError("suffix must contain one shared row")
    if not distances or sorted(set(distances)) != list(distances):
        raise ValueError("distances must be unique and increasing")
    if distances[0] < 1 or distances[-1] > suffix.shape[1]:
        raise ValueError("distance outside shared suffix")
    _, state = model(prefix, return_state=True)
    reset = None
    rows = []
    previous = 0
    for distance in distances:
        shared = suffix[:, previous:distance].expand(2, -1)
        logits, state = model(shared, state, return_state=True)
        reset_logits, reset = model(shared, reset, return_state=True)
        rows.append({
            "distance": distance,
            "recurrent_linf_by_layer": [
                float((v[0] - v[1]).abs().max()) for v in state.layers
            ],
            "fast_linf_by_layer": [
                float((v[0] - v[1]).abs().max()) for v in state.fast_memory
            ],
            "slow_linf_by_layer": [
                float((v[0] - v[1]).abs().max()) for v in state.slow_memory
            ],
            "last_logit_linf": float((logits[0, -1] - logits[1, -1]).abs().max()),
            "reset_control_linf": float(
                (reset_logits[0, -1] - reset_logits[1, -1]).abs().max()
            ),
        })
        previous = distance
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-json", type=Path)
    parser.add_argument("--weights", type=Path, help="Exported model state_dict, not optimizer checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 53])
    parser.add_argument("--distances", nargs="+", type=int, default=[16, 64, 256, 1024, 4096])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.weights and not args.candidate_json:
        parser.error("--weights requires the exact --candidate-json")
    candidate = json.loads(args.candidate_json.read_text()) if args.candidate_json else tiny_candidate()
    runs = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = ANCOmegaModel(candidate).to(args.device, dtype=getattr(torch, args.dtype)).eval()
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        rng = torch.Generator().manual_seed(seed + 1000)
        prefix = torch.randint(0, 256, (2, 64), generator=rng).to(args.device)
        suffix = torch.randint(0, 256, (1, max(args.distances)), generator=rng).to(args.device)
        runs.append({
            "seed": seed,
            "parameters": model.count_parameters(),
            "curve": retention_curve(model, prefix, suffix, args.distances),
        })
    report = {
        "schema": "anc-paired-prefix-retention-v1",
        "weight_source": "provided_state_dict" if args.weights else "random_initialization",
        "torch_version": str(torch.__version__), "device": args.device, "dtype": args.dtype,
        "prefix_tokens": 64, "runs": runs,
        "interpretation": "Identical random suffix; numerical signal is not semantic recall.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
