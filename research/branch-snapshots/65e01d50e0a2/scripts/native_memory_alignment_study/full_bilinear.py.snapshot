"""Frozen native recurrent/matrix readout: equal 64x32 feature budget.

Only a linear bilinear head is optimized; no external pretrained model.
Separate lexical choices, not ordinary LM token generation.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import aligned_readout as ar
import query_recall as qr
import realtext_credit as old

LAGS = (0, 1, 8, 32, 64, 128, 192)
PRIMARY = (64, 128)


class FullBilinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(64, 32))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, state, words):
        return torch.einsum("bi,ij,bqj->bq", state, self.weight, words) + self.bias


def features(states, arm):
    if arm not in ("matrix", "recurrent", "zero"):
        raise ValueError(arm)
    parts = [
        F.normalize((m[..., :4] if arm == "matrix" else h).flatten(1),
                    dim=-1, eps=1e-4)
        for h, m in states
    ]
    x = torch.cat(parts, dim=1)
    return torch.zeros_like(x) if arm == "zero" else x


def partition():
    rows, _, _, _ = qr.prep("bilinear-pins.json")
    held = [r for r in rows if not r[1]]
    dev = [r for r in rows if r[1] and r[0] == "logging.rst"]
    dev_words = {x[1].lower() for r in dev for x in r[2:4]}
    train = [r for r in rows if r[1] and r[0] != "logging.rst"
             and not any(x[1].lower() in dev_words for x in r[2:4])]
    groups = [train, dev, held]
    assert all(len(g) >= 50 for g in groups)
    words = [{x[1].lower() for r in g for x in r[2:4]} for g in groups]
    assert all(not words[i] & words[j] for i in range(3) for j in range(i+1, 3))
    return groups


@torch.no_grad()
def extract(m, rows, lags):
    out = {}
    for lag in lags:
        groups = []
        for i in range(0, len(rows), 48):
            rr = rows[i:i+48]
            p, w, y = ar.batch(rr, lag, [False]*len(rr))
            _, states = m(p)
            _, query = m(w)
            q = F.normalize(query[-1][0].reshape(p.shape[0], 2, 32), dim=-1)
            groups.append((features(states, "matrix"), features(states, "recurrent"), q, y))
        out[lag] = tuple(torch.cat(t) for t in zip(*groups, strict=True))
    return out


def arm_features(data, arm):
    m, h, q, y = data
    return (m if arm == "matrix" else h if arm == "recurrent" else torch.zeros_like(h)), q, y


def score(head, data, arm):
    x, q, y = arm_features(data, arm)
    z = head(x, q)
    swap = head(x.reshape(-1, 2, 64).flip(1).reshape_as(x), q)
    reset = head(torch.zeros_like(x), q)
    return z, swap, reset, y


def scores_for(head, data, arm):
    z, _, _, y = score(head, data, arm)
    true = z.gather(1, y[:, None]).flatten()
    false = z.gather(1, (1-y)[:, None]).flatten()
    return true, false


def threshold_from_dev(head, dev, arm):
    negatives = torch.cat([scores_for(head, dev[l], arm)[1] for l in PRIMARY])
    # Strict > threshold makes ties conservative. At most 5% dev false accepts.
    k = max(1, int(0.95 * negatives.numel()) + 1)
    return float(negatives.kthvalue(k).values)


@torch.no_grad()
def evaluate(head, data, arm, threshold, rows, lag):
    z, sw, reset, y = score(head, data, arm)
    t, f = scores_for(head, data, arm)
    pred = z.argmax(1) == y
    # Both independent contexts must rank the correct choice, not just pair assignment.
    # Two absent options: use candidates from another pair, both absent in the full prefix.
    x, q, _ = arm_features(data, arm)
    absent_scores = []
    for i, row in enumerate(rows):
        for j in range(1, len(rows)):
            other = (i+j) % len(rows)
            a, b = rows[other][2:4]
            p0, p1 = row[2][2]+row[5][:lag], row[3][2]+row[5][:lag]
            if all(v[1].lower() not in p.lower() for v in (a,b) for p in (p0,p1)):
                query = q[2*other:2*other+1].expand(2,-1,-1)
                absent_scores.append(head(x[2*i:2*i+2], query).max(1).values)
                break
    no_answer = torch.cat(absent_scores) if absent_scores else torch.empty(0)
    return {
        "accuracy": float(pred.float().mean()),
        "both": float(pred.reshape(-1,2).all(1).float().mean()),
        "swap": float((sw.argmax(1)==y).float().mean()),
        "reset": float((reset.argmax(1)==y).float().mean()),
        "independent_recall": float((t>threshold).float().mean()),
        "independent_false_accept": float((f>threshold).float().mean()),
        "no_answer_false_accept": float((no_answer>threshold).float().mean()) if len(no_answer) else None,
        "no_answer_n": len(no_answer),
        "pairs": len(rows),
        "mean_margin": float((t-f).mean()),
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int)
    p.add_argument("--steps",type=int,default=600)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    train, dev, hold = partition()
    m, s=qr.build(args.seed)
    m.eval()
    for par in m.parameters():
        par.requires_grad_(False)
    original={k:v.clone() for k,v in m.state_dict().items()}
    train_features=extract(m,train,PRIMARY)
    dev_features=extract(m,dev,PRIMARY)
    held_features=extract(m,hold,LAGS)
    reports=[]
    for arm in ("matrix","recurrent","zero"):
        head=FullBilinear()
        opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01)
        rng=random.Random(20261224+args.seed)
        digest=hashlib.sha256()
        examples=0
        for step in range(args.steps):
            lag=PRIMARY[step%2]
            x,q,y=arm_features(train_features[lag],arm)
            pairs=rng.sample(range(len(train)),min(len(train),32))
            idx=torch.tensor([v for i in pairs for v in (2*i,2*i+1)])
            digest.update(idx.numpy().tobytes())
            z=head(x[idx],q[idx]); labels=y[idx]
            binary=F.one_hot(labels,2).float()
            loss=F.cross_entropy(z,labels)+F.binary_cross_entropy_with_logits(z,binary)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            assert torch.isfinite(loss)
            examples+=len(idx)
        with torch.no_grad():
            threshold=threshold_from_dev(head,dev_features,arm)
            report=dict(seed=args.seed,arm=arm,steps=args.steps,head_parameters=2049,
                        base_parameters=sum(p.numel() for p in m.parameters()),train_pairs=len(train),
                        dev_pairs=len(dev),heldout_pairs=len(hold),pair_context_exposures=examples,
                        binary_labels=2*examples,sampler_sha=digest.hexdigest(),threshold=threshold,
                        train={str(l):evaluate(head,train_features[l],arm,threshold,train,l) for l in PRIMARY},
                        dev={str(l):evaluate(head,dev_features[l],arm,threshold,dev,l) for l in PRIMARY},
                        hold={str(l):evaluate(head,held_features[l],arm,threshold,hold,l) for l in LAGS})
        path=Path(f"bilinear-{args.seed}-{arm}.pt")
        torch.save(dict(head=head.state_dict(),optimizer=opt.state_dict(),seed=args.seed,arm=arm,
                        threshold=threshold,base_sha=json.load(open(f"pair-{args.seed}-floor.json"))["checkpoint_sha256"]),path)
        report["head_sha"]=old.sha(path.read_bytes())
        Path(f"bilinear-{args.seed}-{arm}.json").write_text(json.dumps(report,allow_nan=False))
        print(args.seed,arm,report["hold"],flush=True)
        reports.append(report)
    assert all(torch.equal(v,original[k]) for k,v in m.state_dict().items())
    assert len({r["sampler_sha"] for r in reports})==1
    print("Frozen weights unchanged; matched order verified.",flush=True)


if __name__=="__main__":
    main()
