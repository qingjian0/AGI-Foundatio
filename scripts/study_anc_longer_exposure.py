"""One staged serial ANC CPU curve on pinned, distinct real-text windows."""
import argparse
import hashlib
import json
import math
import time
import subprocess
from pathlib import Path

import torch
from torch.nn import functional as F
from scripts import study_anc_omega_cpython_byte as pilot
from scripts.stage_anc_byte_checkpoint_handoff import EVAL
from scripts.study_anc_byte_context128_time import FRESH_SOURCES, TRAIN_EXPANSION, fresh_panel

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("intro", "modules", "errors", "data", "julia", "rust"):
        p.add_argument(name, type=Path)
    p.add_argument('--seed', type=int, choices=(211,307,401), required=True)
    args = p.parse_args()
    chapters = {"intro": pilot.pinned(args.intro, pilot.TRAIN),
                **{n: pilot.pinned(getattr(args, n), info) for n, info in TRAIN_EXPANSION.items()}}
    docs = tuple(chapters.values())
    hold = pilot.pinned(args.data, EVAL)
    start = next(i for i in range(1024, len(hold)-1024, 1025)
                 if all(hold[j:j+32] not in doc for doc in docs for j in range(i, i+994)))
    panels = {"cpython": (hold[start:start+1025], (start, start+1025))}
    for (name, info), path in zip(FRESH_SOURCES.items(), (args.julia, args.rust), strict=True):
        panels[name] = fresh_panel(pilot.pinned(path, info), docs)
    context, requested = 128, 256
    sha = lambda value: hashlib.sha256(value).hexdigest()
    available, seen = {}, set()
    for name, doc in chapters.items():
        available[name] = []
        for i in range(128, len(doc)-context, context+1):
            window = doc[i:i+context+1]
            assert len(window) == context+1
            key = sha(window[1:])
            if key not in seen:
                available[name].append((name, i, window, key))
                seen.add(key)
    selected = []
    for i in range(max(map(len, available.values()))):
        selected.extend(group[i] for group in available.values() if i < len(group))
        if len(selected) >= requested:
            break
    selected = selected[:requested]
    # Freeze the first round-robin allocation, then train in chapter blocks.
    windows = sorted(selected, key=lambda w: (tuple(chapters).index(w[0]), w[1]))
    count = len(windows)
    assert count * context > 10_240 and len({w[3] for w in windows}) == count
    assert len({(w[0], w[1]+j) for w in windows for j in range(1, context+1)}) == count*context
    ev = pilot.evaluator
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    _, candidate = ev.trainer.load_model_candidate(ev.MANIFEST)
    model = ev.trainer.build_training_model(candidate, activation_checkpoint_chunk_size=64)
    assert model.count_parameters() == 99_807_776
    assert model.parameter_manifest()["solution"]["backend"] == "torch_serial"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, foreach=False)
    milestones = {0, count//4, count//2, 3*count//4, count}
    curve, losses, elapsed = {}, [], 0.0
    for step in range(count+1):
        if step in milestones:
            model.eval()
            with torch.no_grad():
                curve[step] = {name: ev._score_bytes(model, panel, context, torch.device("cpu"))["bits_per_byte"]
                               for name, (panel, _) in panels.items()}
        if step == count:
            break
        model.train()
        ids = torch.tensor(list(windows[step][2]), dtype=torch.long)[None]
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].flatten())
        loss.backward()
        if step+1 in milestones:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        elapsed += time.perf_counter() - start
        value = float(loss.detach())
        assert math.isfinite(value)
        losses.append(value)
    data = dict(study_only=True, formal_release=False, hardware="CPU", seed=args.seed, lr=3e-5, threads=2,
                scope="single fresh serial ANC run; zero state per window; no ability or architecture comparison",
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                parameters=model.count_parameters(), context=context, requested_updates=requested,
                actual_updates=count, processed_target_bytes=count*context, distinct_target_positions=count*context,
                distinct_target_sequences=count, window_ledger=[[n, i, h] for n, i, _, h in windows],
                source_composition={n: sum(w[0] == n for w in windows) for n in chapters},
                source_hashes={n: sha(doc) for n, doc in chapters.items()},
                panels={name: {"span": span, "sha256": sha(panel), "scored_bytes": len(panel)-1}
                        for name, (panel, span) in panels.items()},
                bpb_by_update=curve, update_seconds=elapsed, loss_at_update={n: losses[n-1] for n in milestones if n})
    print(json.dumps(data, allow_nan=False, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()
