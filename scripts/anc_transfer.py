"""Causal mixture over 11 fixed byte predictors, reset each window."""
import math
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import torch

from agi_ai.anc_scalable import ScalableANC
from scripts.anc_curve import events


@torch.no_grad()
def main():
    ck = torch.load("evidence/language.pt", map_location="cpu", weights_only=True)
    r = ck["report"]
    model = ScalableANC(**r["config"]).use_memory_backend("chunked")
    model.load_state_dict(ck["model"])
    model.eval()
    with gzip.open("evidence/counts.json.gz", "rt") as f:
        sig, raw = json.load(f)
    assert sig == [r["train_sha256"], r["steps"], r["seed"]]
    counts = {bytes.fromhex(k): v for k, v in raw.items()}
    totals = Counter()
    for k, v in counts.items():
        totals[k[:-1]] += v
    grid = torch.linspace(0, 1, 11, dtype=torch.double)
    for name in sys.argv[1:]:
        w = torch.tensor(list(Path(name).read_bytes())).unfold(0, 129, 128)
        a = torch.cat([model(b[:, :-1])[0].double().softmax(-1).gather(
            -1, b[:, 1:, None]).squeeze(-1) for b in w.split(16)])
        p = []
        for row in w:
            for y, contexts in events(bytes(row.tolist())):
                v = 1/256
                for c in contexts:
                    v = (counts.get(c+bytes([y]), 0)+8*v)/(totals[c]+8)
                p.append(v)
        b = torch.tensor(p, dtype=torch.double).view_as(a)
        experts = a[..., None]*(1-grid)+b[..., None]*grid
        # Predict byte t using likelihood through byte t-1 only.
        logw = torch.zeros_like(experts)
        logw[:, 1:] = experts[:, :-1].log().cumsum(1)
        adaptive = (logw.softmax(-1)*experts).sum(-1)
        assert torch.allclose(adaptive[:, 0], (a[:, 0]+b[:, 0])/2)
        assert torch.allclose(adaptive.log().sum(1),
                              experts.log().sum(1).logsumexp(-1)-math.log(11))
        print("TRANSFER", name, a.numel(), *[float(-x.log2().mean())
              for x in (a, b, (a+b)/2, adaptive)])


if __name__ == "__main__":
    main()
