"""Matched retrieval LM test on unseen prose templates and counterfactual writes."""
import argparse
import json
import random

import torch
from torch.nn import functional as F

from native_retrieval_lm import RetrievalLM

KEYS = ("Ava", "Ben", "Eli", "Ira", "Leo", "Mia", "Nia", "Zoe")


def example(rng, held=False):
    a, b, c = rng.sample(KEYS, 3)
    stale, latest, intact, decoy = rng.sample("12345678", 4)
    if held:
        context = lambda x, y: f"{a} stored {x}. {b} stored {intact}. Revision: {a} now has {y}. {c} stored {decoy}. "
        query = lambda k: f"Current number for {k}:"
    else:
        context = lambda x, y: f"{a} picks {x}. {b} picks {intact}. Update {a} to {y}. {c} picks {decoy}. "
        query = lambda k: f"What did {k} pick last?"
    left, right = context(stale, latest), context(latest, stale)
    return [(left + query(a), latest), (right + query(a), stale),
            (left + query(b), intact), (right + query(b), intact)], (stale, latest, decoy)


def encode(examples):
    texts, values = zip(*examples)
    ids = [list(s.encode("ascii")) for s in texts]
    assert len({len(x) for x in ids}) == 1
    return torch.tensor(ids), torch.tensor([ord(s) for s in values])


@torch.inference_mode()
def evaluate(model, seed, held, mode):
    rng = random.Random(seed)
    cases = [example(rng, held) for _ in range(96)]
    x, y = encode([p for group, _ in cases for p in group])
    model.enabled = mode != "read_off"
    handle = None
    if mode == "rotated_values":
        # All prefix positions are visible to the final query. Rotate only its
        # value sources; intermediate outputs are not inspected.
        handle = model.v.register_forward_hook(lambda _m, _i, out: out.roll(1, 1))
    try:
        pred = torch.cat([model(z)[:, -1].argmax(-1) for z in x.split(16)]).reshape(-1, 4)
    finally:
        if handle is not None:
            handle.remove()
    hits = pred.eq(y.reshape(-1, 4))
    wrong_stale = torch.tensor([[ord(stale), ord(latest)] for _, (stale, latest, _) in cases])
    decoy = torch.tensor([ord(d) for _, (_, _, d) in cases])
    return dict(maps=len(cases), both_updated=int(hits[:, :2].all(1).sum()),
                retained_both=int(hits[:, 2:].all(1).sum()),
                joint_all=int(hits.all(1).sum()), stale=int(pred[:, :2].eq(wrong_stale).sum()),
                decoy=int(pred[:, :2].eq(decoy[:, None]).sum()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=200)
    args = p.parse_args()
    torch.set_num_threads(1)
    for enabled in (False, True):
        torch.manual_seed(args.seed)
        model = RetrievalLM(enabled)
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        rng = random.Random(args.seed + 321)
        model.train()
        for _ in range(args.steps):
            # Two complete same-bag counterfactual maps in every batch.
            x, y = encode([p for _ in range(2) for p in example(rng)[0]])
            loss = F.cross_entropy(model(x)[:, -1], y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        model.eval()
        report = dict(seed=args.seed, steps=args.steps, trained_retrieval=enabled,
                      parameters=sum(p.numel() for p in model.parameters()), results={})
        for held in (False, True):
            modes = ("aligned", "read_off", "rotated_values") if enabled else ("read_off",)
            report["results"]["unseen_templates" if held else "familiar_templates"] = {
                mode: evaluate(model, 97_333, held, mode) for mode in modes}
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
