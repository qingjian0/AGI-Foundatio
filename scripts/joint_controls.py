"""Paired CPU grid comparison. Run with PYTHONPATH=src python scripts/joint_controls.py OUT."""
import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import torch

from agi_ai.joint_cores import DEFAULT_CORES

if __package__:
    from .unified_learning import TRAIN, TRANSFER, Collective, episode, experience
else:
    from unified_learning import TRAIN, TRANSFER, Collective, episode, experience


def isolate(initial, name):
    model = deepcopy(initial)
    if name == "joint":
        return model
    for key in list(model.cores):
        if key != name:
            del model.cores[key]
    if name != "c":
        model.kv = None
    model.mix = torch.nn.Parameter(torch.zeros(1))
    return model


def evaluate(model, seed, name, phase, stream):
    results = []
    for wall in TRANSFER:
        row = model.play_episode("direct", wall)
        row.update(seed=seed, arm=name, phase=phase)
        print(json.dumps(row), file=stream, flush=True)
        results.append(row)
    return results


def compare(left, right):
    """Positive step savings favor right. Never discard failed layouts silently."""
    pairs = []
    for a, b in zip(left, right, strict=True):
        if a["wall"] != b["wall"] or a["seed"] != b["seed"]:
            raise ValueError("unpaired evaluations")
        both = a["verified"] and b["verified"]
        pairs.append({"wall": a["wall"], "left_ok": a["verified"], "right_ok": b["verified"],
                      "steps_saved": a["steps"] - b["steps"] if both else None})
    return pairs


def run_seed(seed, demos, steps, stream):
    torch.manual_seed(seed)
    initial = Collective(DEFAULT_CORES)
    inputs = torch.cat([x for x, _ in demos])
    labels = torch.cat([y for _, y in demos])
    results = {}
    trained = {}
    for name in (*DEFAULT_CORES, "joint"):
        model = isolate(initial, name)
        model.examples.extend(demos)
        before = evaluate(model, seed, name, "before", stream)
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        start = time.perf_counter()
        model.train()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = model.joint_loss(inputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        elapsed = time.perf_counter() - start
        after = evaluate(model, seed, name, "after", stream)
        trained[name] = after
        results[name] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_seconds": elapsed,
            "before_vs_after": compare(before, after),
            "verified": [sum(r["verified"] for r in rows) for rows in (before, after)],
            "total_steps": [sum(r["steps"] for r in rows) for rows in (before, after)],
        }
    for name in DEFAULT_CORES:
        results[name]["trained_vs_joint"] = compare(trained[name], trained["joint"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=60, help="Full-batch updates per arm")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False)
    routes = [episode([], "plain", wall, 96) for wall in TRAIN]
    if not all(row["verified"] for row in routes):
        raise RuntimeError("unverified training route")
    demos = [example for row in routes for example in experience(row)]
    report = {"torch": torch.__version__, "updates": args.steps, "routes": routes,
              "examples": len(demos), "transfer": TRANSFER, "seeds": {}}
    with (args.out / "episodes.jsonl").open("x") as stream:
        for seed in (17, 29, 43):
            report["seeds"][seed] = run_seed(seed, demos, args.steps, stream)
            print("Completed seed", seed, flush=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
