"""Closed-loop grid exploration with learned transitions and optional ANC replay."""
import argparse
import json
from pathlib import Path

import torch

from agi_ai.active_exploration import CUSUM
from agi_ai.anc_evidence_bank import ANCEvidenceBank
from agi_ai.belief_state import build_gridworld_belief_filter
from agi_ai.joint_cores import ANC_FAMILIES, build_model, logits
from agi_ai.world_model import ACTIONS, GridWorld, TabularWorldModel, WorldSpec


def tokens(text):
    return torch.tensor([list(text.encode())])


def features(models, ids):
    # Each core gets equal weight. Keep all 256 byte scores for retrieval.
    return torch.stack([logits(m, ids)[0].float() for m in models])


def address(values):
    # Endpoint and mean are observable proxies, not native recurrent state.
    return (values.mean(1).flatten(), values[:, -1].flatten(), values[:, 0].flatten())


@torch.inference_mode()
def episode(models, mode, wall, limit, *, adaptive=False, packed=False, advisor=None):
    goal = (2, 2)
    world = GridWorld(WorldSpec(3, 3, static_obstacles=frozenset([wall]), goal_position=goal))
    belief = build_gridworld_belief_filter(world)
    memory = ANCEvidenceBank(capacity=32)
    learned = TabularWorldModel()
    start = state = world.initial_state()
    trace = []
    monitor = CUSUM(target_mean=0.25, allowance=0.05, threshold=1.2)
    alarms = []
    indexed = 0
    cooldown = 0
    for step in range(limit):
        estimate, confidence = belief.most_likely_state()
        query = tokens(f"{estimate.x},{estimate.y}>")
        actions = ACTIONS[:4]
        hits = []
        if mode != "plain":
            values = features(models, query)
            if len(memory) and mode == "replay" and cooldown == 0:
                if packed and len(memory) >= 8:
                    memory.build_ivf_index(clusters=4, train_size=len(memory), compress=False)
                    indexed += 1
                selected = memory.retrieve(*address(values), top_k=1)
                hits = [hit.position for hit in selected]
                prefix = memory.replay_tokens(selected, separator_byte=10)
                values = features(models, torch.cat((prefix, query[0]))[None])
            indices = [ord(a[0]) for a in actions]
            votes = values[:, -1, indices].softmax(-1).mean(0).tolist()
            actions = tuple(a for _, a in sorted(zip(votes, actions, strict=True),
                                                 key=lambda item: -item[0]))
            if advisor and cooldown == 0:
                actions = advisor(estimate, actions, trace)
        action = learned.choose_exploration_action(estimate, actions)
        transition = world.step(state, action)
        belief.update(action, transition.observation)
        learned.update(transition)
        cooldown = max(0, cooldown - 1)
        if adaptive and monitor.update(max(0.25, float(state == transition.next_state)))["alarm"]:
            cooldown = 3
            alarms.append(step)
            monitor.reset()
        state = transition.next_state
        trace.append([step, action, state.position, confidence, hits])
        if mode == "replay":
            note = tokens(f"{estimate.x},{estimate.y}>{action[0]}>{state.x},{state.y}")
            memory.write(note[0], *address(features(models, note)), position=step)
        if transition.done:
            break
    route = learned.plan(start, goal)
    cursor = world.initial_state()
    for action in route or []:
        cursor = world.step(cursor, action).next_state
    return {"alarms": alarms, "indexed": indexed, "mode": mode, "wall": wall, "steps": len(trace), "trace": trace,
            "route": route, "verified": cursor.position == goal, "notes": len(memory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    groups = {}
    for path in sorted(args.weights.rglob("anc-*.pt")):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        spec = ckpt["spec"]
        family = "omega" if spec["family"] == "anc_omega" else spec["family"]
        if family not in ANC_FAMILIES:
            parser.error(f"unsupported family {family}")
        model, expected = build_model(family)
        if expected != spec:
            parser.error(f"configuration mismatch in {path}")
        model.load_state_dict(ckpt["weights"], strict=True)
        group = groups.setdefault(ckpt["seed"], {})
        if family in group:
            parser.error(f"duplicate checkpoint {path}")
        group[family] = model.eval()
    if not groups:
        parser.error("missing ANC checkpoints")
    if args.require_all and (set(groups) != {17, 29, 43} or any(len(g) != len(ANC_FAMILIES) for g in groups.values())):
        parser.error("expected four families for each of seeds 17, 29, 43")
    with args.out.open("x", encoding="utf-8") as out:
        for seed, group in groups.items():
            variants = [(key, [value]) for key, value in group.items()]
            if len(group) == len(ANC_FAMILIES):
                variants.append(("ensemble", list(group.values())))
            for family, models in variants:
                for mode in ("plain", "direct", "replay"):
                    rows = [episode(models, mode, wall, args.limit)
                            for wall in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2))]
                    for row in rows:
                        row.update(seed=seed, family=family, address="logits-v1")
                        print(json.dumps(row), file=out)
                    print("GRID", family, seed, mode, sum(r["verified"] for r in rows),
                          sum(r["steps"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
