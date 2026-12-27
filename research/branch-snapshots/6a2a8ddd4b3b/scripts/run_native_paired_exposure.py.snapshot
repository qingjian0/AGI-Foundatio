"""Paired native CPU exposure probe: fixed tokenizer, synthetic small authored supplements."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile

from run_native_cpython_pilot import REV, ARCHIVE_SHA256, REVERSIBLE_TRAINER_REV, score_diagnostic, sha
from audit_native_holdouts_v2 import norm, ngrams

STEPS, TARGETS = 12, 127


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for fld in ("repo", "archive", "fit", "supplements", "fixture", "report"):
        p.add_argument("--" + fld, type=Path, required=True)
    p.add_argument("--arm", choices=("zh", "en"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, choices=(12, 36), default=12)
    p.add_argument("--exclude-panel", type=Path, action="append")
    p.add_argument("--placement", choices=("distributed", "early", "late"), default="distributed")
    p.add_argument("--dose-slots", type=int, choices=(0, 1, 2, 3),
                   help="Nested replacements in 12 updates: 0, 1, 2 or 3 Chinese windows")
    a = p.parse_args()
    repo = a.repo.resolve()
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True)
    if rev != REVERSIBLE_TRAINER_REV or dirty or sha(a.archive) != ARCHIVE_SHA256:
        raise ValueError("Unpinned input")
    sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
    import torch
    from experiment_reversible_sentencepiece import fit
    from agi_ai.reversible_codec import escape, unescape
    from agi_ai.lm100m.model import AGI100MLM, LMConfig

    # Do not read the sealed test or model-validation chapter at all.
    with tarfile.open(a.archive, "r:gz") as arc:
        prefix = f"cpython-{REV}/Doc/tutorial"
        train = [arc.extractfile(m).read().decode("utf-8") for m in sorted(arc.getmembers(), key=lambda x: x.name)
                 if m.isfile() and Path(m.name).parent.as_posix() == prefix and m.name.endswith(".rst")
                 and Path(m.name).name not in {"index.rst", "classes.rst", "stdlib2.rst"}]
    assert len(train) == 14
    fit_extra = json.loads(a.fit.read_text(encoding="utf-8"))
    extras = json.loads(a.supplements.read_text(encoding="utf-8"))
    held = json.loads(a.fixture.read_text(encoding="utf-8"))["docs"]
    if a.exclude_panel:
        excluded = [row for panel in a.exclude_panel
                    for row in json.loads(panel.read_text(encoding="utf-8"))["docs"]]
        for row in held:
            n = norm(row["body"])
            for d in train + fit_extra + [e["body"] for e in excluded]:
                t = norm(d)
                if n in t or t in n or ngrams(n) & ngrams(t):
                    raise ValueError(f"Confirmation panel overlaps prior material: {row['id']}")
    for collection in (fit_extra, extras["en"], extras["zh"]):
        for d in collection:
            assert all(norm(d) not in norm(h["body"]) and norm(h["body"]) not in norm(d)
                       and not ngrams(norm(d)) & ngrams(norm(h["body"])) for h in held)
    tokenizer, model_bytes = fit(train + fit_extra, escape, 16384)

    def encode(body):
        ids = tokenizer.encode(escape(body), out_type=int)
        assert ids and unescape(tokenizer.decode(ids)) == body
        return ids

    device = torch.device("cpu")
    evaluation = {c: [] for c in ("zh", "en", "code")}
    for row in held:
        raw = row["body"].encode()
        tokens = encode(row["body"])
        assert len(tokens) <= 128
        evaluation[row["category"]].append((digest(raw), len(raw), tokens))
    eos = tokenizer.eos_id()
    def stream(docs):
        return [piece for doc in docs for piece in (*encode(doc), eos)]

    base, intervention = stream(train), stream(extras[a.arm])
    assert len(intervention) >= TARGETS
    if a.dose_slots is not None and a.arm != "en":
        p.error("Dose arms use English by default with nested Chinese replacements")
    dose_stream = stream(extras["zh"]) if a.dose_slots else []
    if dose_stream:
        assert len(dose_stream) >= TARGETS
    if a.placement != "distributed" and (a.steps != 36 or a.dose_slots != 3):
        p.error("Early/late placements require three windows in 36 steps")
    schedule = (2, 0, 4) if a.steps == 12 else (2, 14, 8)
    source_slot = {}
    if a.placement != "distributed":
        schedule = (0, 1, 2) if a.placement == "early" else (15, 16, 17)
        source_slot = dict(zip(schedule, (2, 8, 14), strict=True))
    zh_slots = set(schedule[:a.dose_slots]) if a.dose_slots is not None else set()
    slot_languages = []
    torch.manual_seed(a.seed)
    model = AGI100MLM(LMConfig()).to(device)
    assert model.trainable_parameter_count() == 97_632_000
    # Hash exact initialized tensor bytes, independent of serialization metadata.
    initial = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        initial.update(name.encode("utf-8") + b"\0")
        initial.update(memoryview(tensor.detach().contiguous().numpy()).cast("B"))
    before = score_diagnostic(model, tokenizer, evaluation, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = torch.Generator().manual_seed(a.seed + 900)
    base_positions = torch.randint(0, len(base)-TARGETS, (a.steps//2,), generator=rng).tolist()
    targets_by_arm = {"common": 0, "exposure": 0}
    windows = {"common": [], "exposure": []}
    model.train()
    for step in range(a.steps):
        if step % 2 == 0:
            start = base_positions[step//2]
            y = base[start:start+TARGETS]
            group = "common"
        else:
            slot = step // 2
            selected = dose_stream if slot in zh_slots else intervention
            slot_languages.append("zh" if slot in zh_slots else a.arm)
            start = (source_slot.get(slot, slot) * TARGETS) % len(selected)
            y = [selected[(start+i) % len(selected)] for i in range(TARGETS)]
            group = "exposure"
        x = torch.tensor([[eos, *y]], dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = model(x, labels=x)["loss"]
        assert math.isfinite(float(loss.detach()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        targets_by_arm[group] += len(y)
        windows[group].append(digest(json.dumps(y).encode()))
    after = score_diagnostic(model, tokenizer, evaluation, device)
    report = dict(initial_weights_sha256=initial.hexdigest(), arm=a.arm, seed=a.seed, steps=a.steps, targets=targets_by_arm, window_hashes=windows,
                  tokenizer_sha256=digest(model_bytes), source_sha=REV, trainer_sha=rev,
                  fixture_sha256=sha(a.fixture), supplements_sha256=sha(a.supplements),
                  fits_sha256=sha(a.fit), supplement_bytes=sum(len(d.encode()) for d in extras[a.arm]),
                  supplement_stream_pieces=len(intervention), parameters=model.trainable_parameter_count(),
                  context=128, shared_learning_rate=3e-4, before=before, after=after,
                  scope="half of targets are repeated authored exposure; no formal corpus or sealed test access")
    if a.dose_slots is not None:
        report["dose_slots"] = a.dose_slots
        report["placement"] = a.placement
        report["exposure_slot_languages"] = slot_languages
        report["achieved_chinese_target_fraction"] = slot_languages.count("zh") / a.steps
        report["chinese_window_hashes"] = [windows["exposure"][i] for i in sorted(zh_slots)]
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print({c: after[c]["bits_per_byte"] - before[c]["bits_per_byte"] for c in evaluation})


if __name__ == "__main__":
    main()
