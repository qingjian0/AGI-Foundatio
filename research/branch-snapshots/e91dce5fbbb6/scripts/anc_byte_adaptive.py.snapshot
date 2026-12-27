"""CPU byte continuation and checkpoint verification."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.anc_scalable import ScalableANC


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--prompt")
    p.add_argument("--length", type=int, default=80)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--heldout", type=Path)
    p.add_argument("--table", type=Path)
    p.add_argument("--build", type=Path)
    p.add_argument("--test", type=Path, action="append")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    r = ck["report"]
    model = ScalableANC(**r["config"]).use_memory_backend("chunked")
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    if a.heldout:
        raw = a.heldout.read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["heldout_sha256"]:
            p.error("evaluation document hash mismatch")
        starts = [(len(raw)-129)*j//15 for j in range(16)]
        v = torch.tensor([list(raw[i:i+129]) for i in starts])
        logits, _ = model(v[:, :-1])
        bpb = F.cross_entropy(logits.flatten(0, 1), v[:, 1:].flatten()).item()/math.log(2)
        if not math.isclose(bpb, r["heldout_bpb"], abs_tol=1e-5):
            raise ValueError("BPB mismatch")
        print("Verified BPB", bpb)
    if not a.table:
        p.error("provide --table")
    import gzip
    from collections import Counter
    from scripts.anc_curve import events
    signature = [r["train_sha256"], r["steps"], r["seed"]]
    if a.build:
        raw = a.build.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == signature[0]
        starts = torch.randint(len(raw)-128, (r["steps"],),
                               generator=torch.Generator().manual_seed(r["seed"]))
        counts = Counter()
        for i in starts.tolist():
            for y, contexts in events(raw[i:i+129]):
                for c in contexts:
                    counts[(c+bytes([y])).hex()] += 1
        with gzip.open(a.table, "wt") as f:
            json.dump([signature, counts], f)
    with gzip.open(a.table, "rt") as f:
        sig, data = json.load(f)
    if sig != signature:
        p.error("table does not match training run")
    counts = {bytes.fromhex(k): v for k, v in data.items()}
    totals = Counter()
    for k, v in counts.items():
        totals[k[:-1]] += v

    def prob(contexts, y):
        v = 1/256
        for c in contexts:
            v = (counts.get(c+bytes([y]), 0)+8*v)/(totals[c]+8)
        return v

    grid = torch.linspace(0, 1, 11, dtype=torch.double)
    def experts(a, b):
        return a[..., None]*(1-grid)+b[..., None]*grid

    # The first evaluation file is development only.
    tuned = None
    for doc in a.test or []:
        windows = torch.tensor(list(doc.read_bytes())).unfold(0, 129, 128)
        values = []
        for w in windows.split(16):
            scores = model(w[:, :-1])[0].double().softmax(-1)
            values.append(scores.gather(-1, w[:, 1:, None]).flatten())
        neural = torch.cat(values)
        ng = torch.tensor([prob(cs, y) for w in windows for y, cs in events(bytes(w.tolist()))],
                          dtype=torch.double)
        e = experts(neural, ng).view(-1, 128, 11)
        if tuned is None:
            tuned = int(e.log().mean((0, 1)).argmax())
        prev = torch.zeros_like(e)
        prev[:, 1:] = e[:, :-1].log().cumsum(1)
        dyn = (prev.softmax(-1)*e).sum(-1)
        assert torch.allclose(dyn.log().sum(1), e.log().sum(1).logsumexp(-1)-math.log(11))
        print("PROSE", doc.name, tuned, *[float(-v.log2().mean()) for v in
              (neural, ng, e[:, :, 5], e[:, :, tuned], dyn)])
    while True:
        try:
            prompt = a.prompt if a.prompt is not None else input("> ")
        except EOFError:
            return
        if not prompt:
            return
        raw = prompt.encode()
        x = torch.tensor([[raw[0]]])
        logw = torch.zeros_like(grid)
        out = bytearray()
        for i in range(1, len(raw)+a.length):
            logits, _ = model(x[:, -128:])
            tail = bytes(x[0, -4:].tolist())
            cs = [tail[len(tail)-j:] for j in range(len(tail)+1)]
            ng = torch.tensor([prob(cs, y) for y in range(256)], dtype=torch.double)
            assert abs(float(ng.sum()) - 1) < 1e-8
            e = experts(logits[0, -1].double().softmax(-1), ng)
            if i < len(raw):
                token = raw[i]
            else:
                token = int(torch.multinomial(e @ logw.softmax(0), 1))
                out.append(token)
            logw += e[token].log()
            x = torch.cat((x, torch.tensor([[token]])), 1)
            if i % 128 == 0:
                x = x[:, -1:]
                logw.zero_()
        print(json.dumps(out.decode(errors="replace"), ensure_ascii=False))
        if a.prompt is not None:
            return


if __name__ == "__main__":
    main()
