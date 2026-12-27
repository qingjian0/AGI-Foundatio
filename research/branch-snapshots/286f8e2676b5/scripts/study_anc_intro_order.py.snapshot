"""CPU-only paired order diagnostic on the exact 128-update Introduction stream."""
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
from scripts.study_anc_byte_context128_time import FRESH_SOURCES, fresh_panel

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("intro", "data", "julia", "rust"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    train = pilot.pinned(args.intro, pilot.TRAIN)
    hold = pilot.pinned(args.data, EVAL)
    start = next(i for i in range(1024, len(hold)-1024, 1025)
                 if all(hold[j:j+32] not in train for j in range(i, i+994)))
    panels = {"cpython": (hold[start:start+1025], (start, start+1025))}
    for (name, info), path in zip(FRESH_SOURCES.items(), (args.julia, args.rust), strict=True):
        panels[name] = fresh_panel(pilot.pinned(path, info), (train,))
    offsets = list(range(128, 128 + 128 * 65, 65))
    batches = [torch.tensor(list(train[i:i+65]), dtype=torch.long)[None] for i in offsets]
    assert all(b.shape == (1, 65) for b in batches)
    sha = lambda value: hashlib.sha256(value).hexdigest()
    data = {"scope": "one-seed CPU staging order diagnostic", "seed": pilot.SEED,
            "target_sha256": sha(b"".join(train[i+1:i+65] for i in offsets)),
            "training_target_bytes": 8192, "lr": 3e-5, "context": 64,
            "panels": {k: {"span": span, "sha256": sha(v), "scored_bytes": len(v)-1}
                       for k, (v, span) in panels.items()}, "arms": {}}
    ev = pilot.evaluator
    _, candidate = ev.trainer.load_model_candidate(ev.MANIFEST)
    device = torch.device("cpu")
    torch.set_num_threads(2)
    for label, order in (("AB", list(range(128))), ("BA", list(range(64,128))+list(range(64)))):
        assert sorted(order) == list(range(len(batches)))
        torch.manual_seed(pilot.SEED)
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
    assert data["arms"]["AB"][0] == data["arms"]["BA"][0]
    print(json.dumps(data, allow_nan=False, sort_keys=True))

if __name__ == "__main__":
    main()
