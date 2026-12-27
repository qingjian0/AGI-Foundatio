"""Train ANC-Omega to infer first/last bit selection from a demonstration."""
import argparse
import itertools
import json
import random

import torch
from torch.nn import functional as F

from agi_ai import joint_cores

SPEC = joint_cores.SPEC
build_model = joint_cores.build_model
logits = joint_cores.logits


def data(middles, mask=False):
    rows = []
    for middle, demo, end, left, right in itertools.product(
            middles, ("01", "10"), (0, -1), "01", "01"):
        query = left + middle + right
        shown = "?" if mask else demo[end]
        text = f"{demo}>{shown};{query}>"
        rows.append((text, ord(query[end]), left != right))
    return (torch.tensor([list(t.encode()) for t, _, _ in rows]),
            torch.tensor([y for _, y, _ in rows]),
            torch.tensor([hard for _, _, hard in rows]))


def experiment(seed, family="omega"):
    torch.manual_seed(seed)
    model, spec = build_model(family)
    print("MODEL", family, sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    mid = [f"{i:04b}" for i in range(16)]
    random.Random(19).shuffle(mid)
    train = data(mid[:12])
    suites = {"train": train, "unseen": data(mid[12:]), "masked": data(mid[12:], True),
                  "longer": data([f"{i:06b}" for i in range(64)])}
    x, y, _ = train
    for step in range(3001):
        if step in (0, 200, 600, 1500, 3000):
            model.eval()
            with torch.no_grad():
                report = {}
                for key, (inputs, labels, hard) in suites.items():
                    pred = logits(model, inputs)[:, -1].argmax(-1)
                    ok = pred == labels
                    report[key] = [int(ok.sum()), len(ok), int(ok[hard].sum()), int(hard.sum())]
                print("RESULT", seed, step, json.dumps(report), flush=True)
            model.train()
        if step == 3000:
            break
        idx = torch.randint(len(y), (64,))
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits(model, x[idx])[:, -1], y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    prefix = "anc" if family == "omega" else f"anc-{family}"
    torch.save({"spec": spec, "weights": model.state_dict(), "seed": seed}, f"{prefix}-{seed}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=joint_cores.ANC_FAMILIES, default="omega")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in (17, 29, 43):
        experiment(seed, args.family)
