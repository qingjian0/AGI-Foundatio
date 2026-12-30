"""Frozen coordinate-policy transfer. PYTHONPATH=src python scripts/grid_shift.py"""
import json
import random
import time
from itertools import combinations, product
from pathlib import Path

import torch
from anc_world_loop import tokens
from joint_controls import DEFAULT_CORES, TRAIN, Collective, episode, experience, isolate

from agi_ai.world_model import ACTIONS, GridWorld, TabularWorldModel, WorldSpec

GOAL = (3, 3)
CELLS = list(product(range(4), repeat=2))
BUDGET = 2.0


def layouts():
    eligible = []
    for walls in combinations([p for p in CELLS if p not in ((0, 0), GOAL)], 3):
        seen = {(0, 0)}
        queue = [(0, 0)]
        for x, y in queue:
            for p in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                if p in CELLS and p not in seen and p not in walls:
                    seen.add(p)
                    queue.append(p)
        if GOAL in seen:
            eligible.append(walls)
    return random.Random(20261229).sample(eligible, 24)


@torch.inference_mode()
def rankings(model):
    model.eval()
    table = {}
    for x, y in CELLS:
        scores = model(tokens(f"{x},{y}>"))[0, -1]
        table[x, y] = tuple(sorted(ACTIONS[:4], key=lambda a: -scores[ord(a[0])].item()))
    return table


def play(table, walls):
    world = GridWorld(WorldSpec(4, 4, frozenset(walls), goal_position=GOAL))
    learned = TabularWorldModel()
    state = world.initial_state()
    moves = []
    for _ in range(48):
        move = learned.choose_exploration_action(state, table[state.position])
        transition = world.step(state, move)
        learned.update(transition)
        moves.append(move)
        state = transition.next_state
        if state.position == GOAL:
            break
    return {"walls": walls, "moves": moves, "steps": len(moves), "ok": state.position == GOAL}


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    maps = layouts()
    routes = [episode([], "plain", wall, 96) for wall in TRAIN]
    if not all(r["verified"] for r in routes):
        raise ValueError("bad demonstration")
    demos = [item for r in routes for item in experience(r)]
    x, y = (torch.cat(batch) for batch in zip(*demos, strict=True))
    results = []
    for seed in (101, 211, 307):
        torch.manual_seed(seed)
        initial = Collective(DEFAULT_CORES)
        for arm in ("ridge", "a", "b", "joint"):
            model = isolate(initial, arm)
            model.examples.extend(demos)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            torch.manual_seed(seed)
            updates = 0
            elapsed = 0.0
            for phase in ("before", "after"):
                if phase == "after":
                    model.train()
                    start = time.process_time()
                    while time.process_time() - start < BUDGET:
                        optimizer.zero_grad(set_to_none=True)
                        model.joint_loss(x, y).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                        updates += 1
                    elapsed = time.process_time() - start
                start_eval = time.process_time()
                table = rankings(model)
                rows = [play(table, walls) for walls in maps]
                results.append({"seed": seed, "arm": arm, "phase": phase, "updates": updates,
                                    "train_cpu": elapsed, "eval_cpu": time.process_time()-start_eval,
                                    "episodes": rows})
    Path("shift.json").write_text(json.dumps(results), encoding="utf-8")
    for arm in ("ridge", "a", "b", "joint"):
        for phase in ("before", "after"):
            runs = [r for r in results if r["arm"] == arm and r["phase"] == phase]
            rows = [e for r in runs for e in r["episodes"]]
            print("SHIFT", arm, phase, len(rows), sum(e["ok"] for e in rows),
                  sum(e["steps"] for e in rows), [r["updates"] for r in runs],
                  round(sum(r["train_cpu"] for r in runs), 3),
                  round(sum(r["eval_cpu"] for r in runs), 3))


if __name__ == "__main__":
    main()
