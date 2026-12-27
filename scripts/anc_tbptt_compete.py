import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from agi_ai.anc_scalable import ScalableANC
from agi_ai.anc_tbptt import detach_state, document_chunks, evaluate_document


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--memory", type=int, default=8)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--output", default="tbptt-results.json")
    a = p.parse_args()
    torch.set_num_threads(1)
    raw = Path(a.corpus).read_bytes()
    cut = int(len(raw)*0.8)
    train = torch.tensor(list(raw[:cut]), dtype=torch.long).unsqueeze(0)
    val = torch.tensor(list(raw[cut:]), dtype=torch.long).unsqueeze(0)
    if train.numel() <= 65 or val.numel() <= 1 or a.steps < 1:
        p.error("need at least 83 input bytes and a positive update count")
    results = {}
    for carry in (False, True):
        torch.manual_seed(a.seed)
        model = ScalableANC(width=32, layers=2, group_dim=8, memory_dim=a.memory)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        state = None
        steps = 0
        count = 0
        start = time.perf_counter()
        while steps < a.steps:
            state = None
            for chunk in document_chunks(train, 64):
                opt.zero_grad(set_to_none=True)
                logits, state = model(chunk[:, :-1], state if carry else None)
                targets = chunk[:, 1:]
                loss = F.cross_entropy(logits.flatten(0,1), targets.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                state = detach_state(state)
                opt.step()
                steps += 1
                count += targets.numel()
                if steps == a.steps:
                    break
        elapsed = time.perf_counter()-start
        metric = evaluate_document(model, val, 64)
        key = "carry" if carry else "reset"
        results[key] = {"bpb": metric["nats"]/math.log(2), "train_tokens": count,
                        "eval_tokens": metric["tokens"], "seconds": elapsed,
                        "parameters": sum(p.numel() for p in model.parameters())}
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "metrics": results[key]}, a.output+"."+key+".pt")
    Path(a.output).write_text(json.dumps(results, indent=2))
    print(json.dumps(results))
if __name__ == "__main__":
    main()
