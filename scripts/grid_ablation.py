"""Compare coordinate representations and per-episode failed-action masks."""
import json
import sys
import time
from pathlib import Path

import torch
from grid_goals import MOVES, encode, greedy
from grid_shift import CELLS, layouts
from grid_targets import targets
from joint_controls import DEFAULT_CORES, Collective, isolate

from agi_ai.world_model import GridWorld, TabularWorldModel, WorldSpec


def relative(pos, goal):
    dx, dy = goal[0] - pos[0], goal[1] - pos[1]
    return [49 + (d > 0) - (d < 0) for d in (dx, dy)] + [48 + min(abs(d), 2) for d in (dx, dy)]


@torch.inference_mode()
def policy(model, codec):
    model.eval()
    tables = {}
    for goal in CELLS[1:]:
        batch = torch.tensor([codec(p, goal) for p in CELLS])
        scores = model(batch)[:, -1]
        tables[goal] = {p: sorted(MOVES, key=lambda m: -scores[i, ord(m[0])].item())
                        for i, p in enumerate(CELLS)}
    return tables


def play(table, walls, goal, mask):
    world = GridWorld(WorldSpec(4, 4, frozenset(walls), goal_position=goal))
    learned = TabularWorldModel()
    state = world.initial_state()
    blocked = set()
    repeats = 0
    moves = []
    for _ in range(48):
        pos = state.position
        options = [a for a in table[pos] if not mask or (pos, a) not in blocked]
        move = learned.choose_exploration_action(state, tuple(options))
        repeats += (pos, move) in blocked
        transition = world.step(state, move)
        if transition.next_state.position == pos:
            blocked.add((pos, move))
        learned.update(transition)
        moves.append(move)
        state = transition.next_state
        if state.position == goal:
            break
    return {"repeats": repeats, "goal": goal, "walls": walls, "moves": moves, "steps": len(moves), "ok": state.position == goal}


def evaluate(tables, arm, seed, encoding):
    for mask in (False, True):
        rows = [play(tables[g], w, g, mask) for w in layouts() for g in targets(w)]
        for outside in (False, True):
            part = [r for r in rows if (max(r["goal"]) == 3) == outside]
            print("GRID", seed, arm, encoding, int(mask), int(outside), len(part),
                  sum(r["ok"] for r in part), sum(r["steps"] for r in part),
                  sum(r["repeats"] for r in part), flush=True)
        for row in rows:
            row.update(seed=seed, arm=arm, encoding=encoding, mask=mask)
            yield row


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rules = {g: {p: greedy(p, g) for p in CELLS} for g in CELLS[1:]}
    seed = int(sys.argv[1])
    rows = list(evaluate(rules, "rule", seed, "greedy")) if seed == 101 else []
    small = [p for p in CELLS if max(p) < 3]
    pairs = [(p, g) for p in small for g in small if p != g]
    for encoding, codec in (("abs", encode), ("rel", relative)):
        x = torch.tensor([codec(p, g) for p, g in pairs])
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
            rows.extend(evaluate(policy(model, codec), arm, seed, encoding))
    Path("ablation.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
