"""Goal conditioning on open 3x3 pairs, evaluated on 4x4 three-wall maps."""
import json
import time
from pathlib import Path

import torch

from grid_shift import CELLS, layouts
from grid_targets import play, targets
from joint_controls import Collective, DEFAULT_CORES, isolate

MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


def greedy(pos, goal):
    x, y = pos
    a, b = goal
    return sorted(MOVES, key=lambda m: abs(x + MOVES[m][0] - a) + abs(y + MOVES[m][1] - b))


def encode(pos, goal):
    return [48 + v for v in (*pos, *goal)]


@torch.inference_mode()
def policy(model):
    model.eval()
    tables = {}
    for goal in CELLS[1:]:
        batch = torch.tensor([encode(p, goal) for p in CELLS])
        scores = model(batch)[:, -1]
        tables[goal] = {p: sorted(MOVES, key=lambda m: -scores[i, ord(m[0])].item())
                        for i, p in enumerate(CELLS)}
    return tables


def evaluate(tables, arm, seed, condition):
    rows = []
    for walls in layouts():
        goals = sorted(targets(walls))
        for i, goal in enumerate(goals):
            shown = goals[(i + len(goals)//2) % len(goals)] if condition == "wrong" else goal
            row = play(tables[shown], walls, goal)
            row.update(shown=shown, arm=arm, seed=seed, condition=condition)
            rows.append(row)
    print("GOALS", arm, seed, condition, len(rows), sum(r["ok"] for r in rows),
          sum(r["steps"] for r in rows), flush=True)
    return rows


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rules = {g: {p: greedy(p, g) for p in CELLS} for g in CELLS[1:]}
    rows = evaluate(rules, "manhattan", 0, "correct")
    small = [p for p in CELLS if max(p) < 3]
    pairs = [(p, g) for p in small for g in small if p != g]
    x = torch.tensor([encode(p, g) for p, g in pairs])
    y = torch.tensor([[ord(greedy(p, g)[0][0])] for p, g in pairs])
    for seed in (101, 211, 307):
        torch.manual_seed(seed)
        initial = Collective(DEFAULT_CORES)
        for arm in ("ridge", "joint"):
            model = isolate(initial, arm)
            model.examples.extend(zip(x.split(1), y.split(1), strict=True))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            model.train()
            start = time.process_time()
            for _ in range(100):
                optimizer.zero_grad(set_to_none=True)
                model.joint_loss(x, y).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            print("CPU", arm, seed, time.process_time() - start)
            tables = policy(model)
            for condition in ("correct", "wrong"):
                rows.extend(evaluate(tables, arm, seed, condition))
    Path("goals.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
