"""Paired wait and goal-switch interventions with a shared final destination."""
import json
import sys
import time
from itertools import product
from pathlib import Path

import torch

from agi_ai.world_model import GridWorld, TabularWorldModel, WorldSpec
from grid_ablation import relative
from grid_gate import table
from grid_goals import greedy
from joint_controls import Collective, DEFAULT_CORES, isolate


def play(order, n, gate, phase, switch, wait):
    mid = n // 2
    walls = frozenset((mid, y) for y in range(n) if y != gate)
    path = ((mid, gate), (mid+1, gate))
    moving = () if phase < 0 else path[phase:] + path[:phase]
    goal = (n-1, n-1 if switch else 0)
    world = GridWorld(WorldSpec(n, n, walls, goal_position=goal, moving_obstacle_path=moving))
    state = world.initial_state()
    learned = TabularWorldModel()
    blocked = set()
    moves = []
    probes = set()
    pending = None
    for step in range(3*n*n):
        if switch and step == 3:
            goal = (n-1, 0)
            pending = None
            world = GridWorld(WorldSpec(n, n, walls, goal_position=goal, moving_obstacle_path=moving))
        pos = state.position
        key = (pos, state.phase)
        ranked = order[goal][pos]
        actions = tuple(a for a in ranked if (key, a) not in blocked)
        preferred = ranked[0]
        if pending is not None:
            action = pending
            pending = None
        elif (wait and (key, preferred) in blocked
              and ((pos, 1-state.phase), preferred) not in blocked
              and (pos, preferred) not in probes):
            probes.add((pos, preferred))
            action = "WAIT"
            pending = preferred
        else:
            action = learned.choose_exploration_action(state, actions or ("WAIT",))
        tr = world.step(state, action)
        learned.update(tr)
        if tr.next_state.position == pos and action != "WAIT":
            blocked.add((key, action))
        moves.append(action)
        state = tr.next_state
        if tr.done:
            break
    return dict(n=n, gate=gate, phase=phase, switch=switch, wait=wait,
                probes=len(probes), moves=moves, ok=state.position == goal)


def evaluate(model, arm, seed):
    for n in (6, 8):
        order = table(model, n)
        for switch in (False, True):
            for wait in (False, True):
                rows = [play(order, n, g, p, switch, wait)
                        for g in range(n) for p in (0, 1)]
                print("WAITGRID", arm, seed, n, int(switch), int(wait), len(rows),
                      sum(r["ok"] for r in rows), sum(r["probes"] for r in rows),
                      sum(len(r["moves"]) for r in rows))
                for row in rows:
                    yield dict(row, arm=arm, seed=seed)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = int(sys.argv[1])
    rows = list(evaluate(None, "rule", seed)) if seed == 101 else []
    small = list(product(range(3), repeat=2))
    pairs = [(p, g) for p in small for g in small if p != g]
    x = torch.tensor([relative(p, g) for p, g in pairs])
    y = torch.tensor([[ord(greedy(p, g)[0][0])] for p, g in pairs])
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
        rows.extend(evaluate(model, arm, seed))
    Path("wait.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
