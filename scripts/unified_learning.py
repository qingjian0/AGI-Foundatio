"""Joint route imitation and frozen transfer across byte models and KV memory."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from anc_rule_probe import build_model, logits
from anc_world_loop import episode, tokens
from torch import nn
from torch.nn import functional as F

from agi_ai.active_exploration import score_experiments
from agi_ai.anc_mixer import ANCMixer
from agi_ai.anc_tbptt import train_document
from agi_ai.explicit_kv_memory_v5_2 import ExplicitKVMemorySequenceModel
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from agi_ai.genesis import Genesis
from agi_ai.world_model import GridWorld, WorldSpec

TRAIN = ((1, 0), (0, 1), (1, 1))
TRANSFER = ((2, 1), (1, 2), (0, 2), (2, 0))


class Collective(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.cores = nn.ModuleDict()
        for name in names:
            if name == "a":
                self.cores[name] = FoundationModel()
            elif name == "b":
                self.cores[name] = FoundationMemoryModel()
            elif name == "mixer":
                config = SimpleNamespace(hidden_size=32, n_heads=4, linear_bias=False, anc_chunk_size=0)
                self.cores[name] = nn.Sequential(nn.Embedding(256, 32), ANCMixer(config), nn.Linear(32, 256))
            elif name not in ("c", "genesis"):
                self.cores[name] = build_model(name)[0]
        self.kv = ExplicitKVMemorySequenceModel() if "c" in names else None
        self.genesis = Genesis() if "genesis" in names else None
        self.mix = nn.Parameter(torch.zeros(len(names)))
        self.examples = []

    def sequence_loss(self, inputs, labels):
        bank = self.kv.empty_memory(len(inputs), inputs.device)
        for key, value in self.examples:
            bank = self.kv.write(bank, key.expand(len(inputs), -1), value.expand(len(inputs), -1))
        initial, _ = self.kv.retrieve(bank, inputs)
        eos = torch.zeros_like(labels)
        pred = self.kv.decode_teacher_forced(initial, torch.cat((eos, labels), 1))
        return F.cross_entropy(pred.flatten(0, 1), torch.cat((labels, eos), 1).flatten())

    def genesis_scores(self, ids):
        # Queries end in x,y> and replay notes end in x,y.
        batch = len(ids)
        query = ids[:, -4:-1] if ids[0, -1] == ord(">") else ids[:, -3:]
        actions = ids.new_tensor(list(b"UDLR"))
        offsets = ids.new_tensor([[0, -1], [0, 1], [-1, 0], [1, 0]])
        keys = torch.cat([k[:, :3] for k, _ in self.examples] + [query[:0]])
        values = torch.cat([v for _, v in self.examples] + [ids[:0, :1]])
        history = keys.expand(batch, -1, -1)
        positions = torch.cat((history, query[:, None]), 1)
        length = positions.size(1)
        xy = positions[:, :, ::2] - ord("0")
        features = torch.cat((xy[:, None].expand(-1, 4, -1, -1),
                              offsets[None, :, None].expand(batch, -1, length, -1)), -1)
        # Hide every duplicate of the current key, including its training label.
        seen = (positions != query[:, None]).any(-1)
        labels = F.pad((values == actions).T.float(), (0, 1))
        predictions, _ = self.genesis(
            features.float().reshape(-1, length, 4),
            labels.expand(batch, -1, -1).reshape(-1, length, 1),
            seen[:, None].expand(-1, 4, -1).reshape(-1, length, 1),
        )
        scores = predictions.new_zeros(batch, 256)
        scores[:, actions] = predictions[:, -1].reshape(batch, 4)
        return scores[:, None].expand(-1, ids.size(1), -1)

    def forward(self, ids):
        outputs = [logits(m, ids) for m in self.cores.values()]
        if self.genesis is not None:
            outputs.append(self.genesis_scores(ids))
        if self.kv is not None:
            bank = self.kv.empty_memory(len(ids), ids.device)
            for key, value in self.examples:
                bank = self.kv.write(bank, key.expand(len(ids), -1), value.expand(len(ids), -1))
            scores, _ = self.kv.read(bank, ids[:, -4:])
            outputs.append(scores[:, None].expand(-1, ids.size(1), -1))
        return (torch.stack(outputs) * self.mix.softmax(0)[:, None, None, None]).sum(0)


def experience(row):
    world = GridWorld(WorldSpec(3, 3, static_obstacles=frozenset([row["wall"]]),
                                goal_position=(2, 2)))
    state = world.initial_state()
    for move in row["route"]:
        yield tokens(f"{state.x},{state.y}>"), tokens(move[0])
        state = world.step(state, move).next_state


def information_policy(state, actions, trace):
    # Infer a single unknown wall from past moves only.
    offsets = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}

    def target(pos, move):
        dx, dy = offsets[move]
        return pos[0] + dx, pos[1] + dy

    possible = set(TRAIN + TRANSFER)
    pos = (0, 0)
    for _, move, after, *_ in trace:
        cell = target(pos, move)
        if cell in possible:
            if after == pos:
                possible.intersection_update([cell])
            else:
                possible.discard(cell)
        pos = after
    if len(possible) < 2:
        return actions
    prior = {cell: 1 / len(possible) for cell in possible}
    probes = {}
    for action in actions:
        dst = target(state.position, action)
        probes[action] = {hit: {c: float((dst == c) == hit) for c in possible}
                          for hit in (False, True)}
    gains = {s.action: s.utility for s in score_experiments(prior, probes)}
    return tuple(sorted(actions, key=lambda a: -gains[a]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", nargs="+", default=["omega", "scalable", "stable", "ridge",
                                                      "a", "b", "c"],
                        choices=["omega", "scalable", "stable", "ridge", "a", "b", "c", "mixer", "genesis"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--advisor", type=Path, help="Optional local chat model")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--passive", action="store_true")
    parser.add_argument("--pretrain-document", type=Path, help="One raw byte document for ScalableANC")
    parser.add_argument("--chunk-length", type=int, default=64)
    args = parser.parse_args()
    if args.pretrain_document is not None:
        if "scalable" not in args.cores or args.chunk_length < 1 or args.resume:
            parser.error("document pretraining requires scalable, positive chunk length and a fresh run")
        document = bytearray(args.pretrain_document.read_bytes())
        if len(document) < 2:
            parser.error("document needs at least two bytes")
    if len(set(args.cores)) != len(args.cores) or args.steps < 1:
        parser.error("use unique cores and positive steps")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    system = Collective(args.cores)
    optimizer = torch.optim.AdamW(system.parameters(), lr=0.001)
    if args.pretrain_document is not None:
        data = torch.frombuffer(document, dtype=torch.uint8).long()[None]
        stats = train_document(system.cores["scalable"], optimizer, data, args.chunk_length)
        print("PRETRAIN", json.dumps(stats), flush=True)
    rounds = 0
    if args.resume:
        saved = torch.load(args.resume, weights_only=True, map_location="cpu")
        if saved["cores"] != args.cores or saved["seed"] != args.seed:
            parser.error("resume requires the original core order and seed")
        system.load_state_dict(saved["weights"], strict=True)
        system.examples = saved["examples"]
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        rounds = saved["rounds"]
    advisor = None if args.passive else information_policy
    if args.advisor:
        from feedback_pilot import local_model

        generate = local_model(args.advisor)

        def advise(state, actions, trace):
            prompt = (f"Grid x,y in 0..2. Goal 2,2. Position {state.position}. "
                      f"Recent actions and outcomes {trace[-4:]}. Choose U D L R.")
            raw, _, _ = generate([{"role": "user", "content": prompt}],
                                 [a[0] for a in actions])
            ranked = tuple(sorted(actions, key=lambda a: a[0] != raw.strip()))
            return ranked if args.passive else information_policy(state, ranked, trace)

        advisor = advise
    with (args.out / "episodes.jsonl").open("x") as log:
        def play(wall, mode, phase):
            row = episode([system.eval()], mode, wall, 96, adaptive=mode == "replay",
                          packed=args.packed, advisor=advisor)
            row["phase"] = phase
            print(json.dumps(row), file=log, flush=True)
            return row

        for wall in TRAIN:
            row = play(wall, "replay", "learn")
            if not row["verified"]:
                raise RuntimeError("unverified trajectory")
            system.examples.extend(experience(row))
            x, y = zip(*system.examples, strict=True)
            system.train()
            for _ in range(args.steps):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(system(torch.cat(x))[:, -1], torch.cat(y).flatten())
                if system.kv is not None:
                    loss = loss + 0.1 * system.sequence_loss(torch.cat(x), torch.cat(y))
                loss.backward()
                nn.utils.clip_grad_norm_(system.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            print("LEARN", wall, len(x), loss.item(), flush=True)
        torch.save({"weights": system.state_dict(), "examples": system.examples,
                    "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
                    "rounds": rounds + 1, "cores": args.cores, "seed": args.seed}, args.out / "joint.pt")
        for mode in ("plain", "direct", "replay"):
            rows = [play(wall, mode, "transfer") for wall in TRANSFER]
            print("TRANSFER", mode, sum(r["verified"] for r in rows),
                  sum(r["steps"] for r in rows), sum(r["indexed"] for r in rows),
                  sum(len(r["alarms"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
