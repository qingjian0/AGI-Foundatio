"""CPU-only paired order diagnostic on fixed 128-update multi-chapter stream."""
import argparse
import gc
import hashlib
import json
import math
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
    windows = [[(n, i, doc[i:i+65]) for i in range(128, 128+65*count, 65)]
               for (n, doc), count in zip(chapters.items(), (43,43,42), strict=True)]
    ordered = [window for group in windows for window in group]
    batches = [torch.tensor(list(b), dtype=torch.long)[None] for _, _, b in ordered]
    assert len(batches) == 128 and all(b.shape == (1,65) for b in batches)
    interleaved = [j for i in range(43) for j in (i, 43+i, 86+i) if j < 128]
    sha = lambda value: hashlib.sha256(value).hexdigest()
    data = {"scope": "CPU staging order diagnostic", "seed": args.seed,
            "target_sha256": sha(b"".join(b[1:] for _, _, b in ordered)),
            "ledger": [[n, i, sha(b[1:])] for n, i, b in ordered],
            "source_hashes": {n: sha(doc) for n, doc in chapters.items()},
            "training_target_bytes": 8192, "lr": 3e-5, "context": 64,
            "panels": {k: {"span": span, "sha256": sha(v), "scored_bytes": len(v)-1}
                       for k, (v, span) in panels.items()}, "arms": {}}
    ev = pilot.evaluator
    _, candidate = ev.trainer.load_model_candidate(ev.MANIFEST)
    device = torch.device("cpu")
    torch.set_num_threads(2)
    arms = [("blocked", list(range(128))), ("interleaved", interleaved)]
    if args.seed == 307:
        arms.reverse()
    for label, order in arms:
        assert sorted(order) == list(range(len(batches)))
        torch.manual_seed(args.seed)
        model = ev.trainer.build_training_model(candidate, activation_checkpoint_chunk_size=64)
        assert model.count_parameters() == 99_807_776
        opt = torch.optim.AdamW(model.parameters(), lr=3e-5, foreach=False)
        scores = {}
        for step in range(129):
            if step in (0, 64, 128):
                scores[step] = {k: ev._score_bytes(model.eval(), v, 64, device)["bits_per_byte"]
                                for k, (v, _) in panels.items()}
            if step == 128:
                break
            model.train()
            ids = batches[order[step]]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 256), ids[:, 1:].reshape(-1))
            if not math.isfinite(float(loss.detach())):
                raise ValueError("nonfinite training loss")
            loss.backward()
            opt.step()
        data["arms"][label] = scores
        del opt, model, loss
        gc.collect()
    assert data["arms"]["blocked"][0] == data["arms"]["interleaved"][0]
    print(json.dumps(data, allow_nan=False, sort_keys=True))

if __name__ == "__main__":
    main()
