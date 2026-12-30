"""Exhaustive reachable targets on the same 24 maps. Policies never see the goal."""
import json
import time
from pathlib import Path

import torch
from grid_shift import BUDGET, CELLS, GOAL, layouts, rankings
from joint_controls import DEFAULT_CORES, TRAIN, Collective, episode, experience, isolate

from agi_ai.world_model import GridWorld, TabularWorldModel, WorldSpec


def targets(walls):
    queue = [(0, 0)]
    for x, y in queue:
        for p in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
            if p in CELLS and p not in walls and p not in queue:
                queue.append(p)
    return queue[1:]


def play(table, walls, goal):
    world = GridWorld(WorldSpec(4, 4, frozenset(walls), goal_position=goal))
    learned = TabularWorldModel()
    state = world.initial_state()
    moves = []
    for _ in range(48):
        move = learned.choose_exploration_action(state, table[state.position])
        transition = world.step(state, move)
        learned.update(transition)
        moves.append(move)
        state = transition.next_state
        if state.position == goal:
            break
    return {"goal": goal, "walls": walls, "moves": moves, "steps": len(moves), "ok": state.position == goal}


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases = [(w, g) for w in layouts() for g in targets(w)]
    routes = [episode([], "plain", wall, 96) for wall in TRAIN]
    if not all(r["verified"] for r in routes):
        raise ValueError("bad demonstration")
    demos = [item for r in routes for item in experience(r)]
    x, y = (torch.cat(batch) for batch in zip(*demos, strict=True))
    results = []
    for name, order in (("right", ("RIGHT", "DOWN", "LEFT", "UP")),
                        ("down", ("DOWN", "RIGHT", "UP", "LEFT"))):
        table = dict.fromkeys(CELLS, order)
        results.append({"arm": name, "phase": "rule", "seed": None,
                            "episodes": [play(table, w, g) for w, g in cases]})
    for seed in (101, 211, 307):
        torch.manual_seed(seed)
        initial = Collective(DEFAULT_CORES)
        for arm in ("ridge", "joint"):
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
                rows = [play(table, w, g) for w, g in cases]
                results.append({"seed": seed, "arm": arm, "phase": phase, "updates": updates,
                                    "train_cpu": elapsed, "eval_cpu": time.process_time()-start_eval,
                                    "episodes": rows})
    Path("targets.json").write_text(json.dumps(results), encoding="utf-8")
    for run in results:
        for fixed in (True, False):
            rows = [e for e in run["episodes"] if (e["goal"] == GOAL) == fixed]
            print("TARGET", run["arm"], run["phase"], run["seed"], fixed,
                  len(rows), sum(e["ok"] for e in rows), sum(e["steps"] for e in rows),
                  run.get("updates", 0), round(run.get("train_cpu", 0), 3))


if __name__ == "__main__":
    main()
