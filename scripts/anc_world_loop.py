"""Closed-loop grid exploration with learned transitions and optional ANC replay."""
import argparse
import json
from pathlib import Path

import torch

from agi_ai.anc_evidence_bank import ANCEvidenceBank, answer_with_evidence
from agi_ai.anc_omega import ANCOmegaModel
from agi_ai.belief_state import build_gridworld_belief_filter
from agi_ai.world_model import ACTIONS, GridWorld, TabularWorldModel, WorldSpec


def tokens(text):
    return torch.tensor([list(text.encode())])


@torch.inference_mode()
def episode(model, mode, wall, limit):
    goal = (2, 2)
    world = GridWorld(WorldSpec(3, 3, static_obstacles=frozenset([wall]), goal_position=goal))
    belief = build_gridworld_belief_filter(world)
    memory = ANCEvidenceBank(capacity=32)
    learned = TabularWorldModel()
    start = state = world.initial_state()
    trace = []
    for step in range(limit):
        estimate, confidence = belief.most_likely_state()
        query = tokens(f"{estimate.x},{estimate.y}>")
        actions = ACTIONS[:4]
        hits = []
        if mode != "plain":
            if len(memory) and mode == "replay":
                answer = answer_with_evidence(model, memory, query, top_k=1)
                scores = answer.logits[0, -1]
                hits = [h.position for h in answer.hits]
            else:
                scores = model(query)[0, -1]
            actions = tuple(sorted(actions, key=lambda a: -float(scores[ord(a[0])])))
        action = learned.choose_exploration_action(estimate, actions)
        transition = world.step(state, action)
        belief.update(action, transition.observation)
        learned.update(transition)
        state = transition.next_state
        trace.append([step, action, state.position, confidence, hits])
        if mode == "replay":
            note = tokens(f"{estimate.x},{estimate.y}>{action[0]}>{state.x},{state.y}")
            _, native, features = model(note, return_state=True, return_features=True)
            memory.write(note[0], features[0].mean(0), native.fast_memory[-1][0].flatten(),
                         native.slow_memory[-1][0].flatten(), position=step)
        if transition.done:
            break
    route = learned.plan(start, goal)
    cursor = world.initial_state()
    for action in route or []:
        cursor = world.step(cursor, action).next_state
    return {"mode": mode, "wall": wall, "steps": len(trace), "trace": trace,
            "route": route, "verified": cursor.position == goal, "notes": len(memory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.out.open("x", encoding="utf-8") as out:
        for path in sorted(args.weights.glob("anc-*.pt")) or [None]:
            if path is None:
                parser.error("missing ANC-Omega checkpoints")
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            model = ANCOmegaModel(ckpt["spec"]).eval()
            model.load_state_dict(ckpt["weights"], strict=True)
            for mode in ("plain", "direct", "replay"):
                rows = [episode(model, mode, wall, args.limit)
                        for wall in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2))]
                for row in rows:
                    row["seed"] = ckpt["seed"]
                    print(json.dumps(row), file=out)
                print("GRID", path.name, mode, sum(r["verified"] for r in rows),
                      sum(r["steps"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
