"""Online optimistic shortest paths with observed destination/phase blocks."""
import json
import sys
import time
from collections import deque
from itertools import product
from pathlib import Path

import torch
from grid_ablation import relative
from grid_gate import table
from grid_goals import MOVES, greedy
from joint_controls import DEFAULT_CORES, Collective, isolate

from agi_ai.world_model import GridWorld, WorldSpec


def plan(start, tick, goal, n, order, blocked, wait):
    queue = deque([(start, tick, None)])
    seen = {(start, tick)}
    while queue:
        (x, y), phase, first = queue.popleft()
        arrival = 1 - phase
        actions = list(order[x, y])
        if wait:
            actions.append("WAIT")
        for action in actions:
            dx, dy = (0, 0) if action == "WAIT" else MOVES[action]
            dest = x + dx, y + dy
            if min(dest) < 0 or max(dest) >= n:
                continue
            key = dest, arrival
            if key in seen or (action != "WAIT" and key in blocked):
                continue
            if dest == goal:
                return first or action
            seen.add(key)
            queue.append((dest, arrival, first or action))
    return None


def play(order, n, gate, phase, switch, wait):
    mid = n // 2
    walls = frozenset((mid, y) for y in range(n) if y != gate)
    path = ((mid, gate), (mid+1, gate))
    moving = () if phase < 0 else path[phase:] + path[:phase]
    goal = (n-1, n-1 if switch else 0)
    world = GridWorld(WorldSpec(n, n, walls, goal_position=goal, moving_obstacle_path=moving))
    state = world.initial_state()
    blocked = set()
    moves = []
    exhausted = False
    for step in range(3*n*n):
        if switch and step == 3:
            goal = (n-1, 0)
            world = GridWorld(WorldSpec(n, n, walls, goal_position=goal, moving_obstacle_path=moving))
        action = plan(state.position, step % 2, goal, n, order[goal], blocked, wait)
        if action is None:
            exhausted = True
            break
        tr = world.step(state, action)
        if action != "WAIT" and tr.next_state.position == state.position:
            dx, dy = MOVES[action]
            blocked.add(((state.x + dx, state.y + dy), (step + 1) % 2))
        moves.append(action)
        state = tr.next_state
        if tr.done:
            break
    ok = state.position == goal
    return {"n": n, "gate": gate, "phase": phase, "switch": switch, "wait": wait,
                "waits": moves.count("WAIT"), "exhausted": exhausted, "collisions": len(blocked),
                "cost": len(moves) if ok else 3*n*n, "moves": moves, "ok": ok}


def evaluate(model, arm, seed):
    for n in (6, 8):
        order = table(model, n)
        for switch in (False, True):
            for wait in (False, True):
                rows = [play(order, n, g, p, switch, wait)
                        for g in range(n) for p in (0, 1)]
                print("PLAN", arm, seed, n, int(switch), int(wait), len(rows),
                      sum(r["ok"] for r in rows), sum(r["waits"] for r in rows),
                      sum(r["cost"] for r in rows), sum(r["exhausted"] for r in rows))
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
    Path("plan.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
