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
    while True:
        try:
            prompt = a.prompt if a.prompt is not None else input("> ")
        except EOFError:
            return
        if not prompt:
            return
        x = torch.tensor([list(prompt.encode())])
        out = bytearray()
        for _ in range(a.length):
            logits, _ = model(x[:, -128:])
            token = torch.multinomial(logits[0, -1].softmax(-1), 1)
            out.append(token.item())
            x = torch.cat((x, token.view(1, 1)), 1)
        print(json.dumps(out.decode(errors="replace"), ensure_ascii=False))
        if a.prompt is not None:
            return


if __name__ == "__main__":
    main()
