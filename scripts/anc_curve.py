"""Matched byte 5-gram with interpolated counts and a fixed probability mixture."""
from collections import Counter
import json
import torch


def events(row):
    for i in range(1, len(row)):
        yield row[i], [row[i-j:i] for j in range(min(i, 4)+1)]


@torch.no_grad()
def measure(model, train, starts, *docs):
    counts, totals = Counter(), Counter()
    for i in starts.tolist():
        for y, contexts in events(train[i:i+129]):
            for c in contexts:
                counts[c, y] += 1
                totals[c] += 1
    result = {}
    for name, raw in zip(("classes", "stdlib"), docs):
        windows = torch.tensor(list(raw)).unfold(0, 129, 128)
        probs = []
        for w in windows.split(16):
            logits = model(w[:, :-1])[0].double()
            probs.append(logits.softmax(-1).gather(-1, w[:, 1:, None]).flatten())
        neural = torch.cat(probs)
        base = []
        for w in windows:
            for y, contexts in events(bytes(w.tolist())):
                p = 1/256
                for c in contexts:
                    p = (counts[c, y] + 8*p)/(totals[c]+8)
                base.append(p)
        ng = torch.tensor(base, dtype=torch.double)
        assert neural.shape == ng.shape
        result[name] = [float(-p.log2().mean()) for p in (neural, ng, (neural+ng)/2)]
    print("CURVE", json.dumps(dict(step=len(starts), entries=len(counts), **result), allow_nan=False))
