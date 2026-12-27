"""Fixed real-text long-context substitution diagnostic, not a long-trained model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile

from audit_native_holdouts_v2 import norm
from run_native_cpython_pilot import REV, sha, state_tensor_sha256


def main():
    p = argparse.ArgumentParser()
    for k in ("repo","archive","run","panel","report"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--window", type=int, choices=(0,64), required=True)
    p.add_argument('--eval-reset', type=int, choices=(0,128), default=0)
    p.add_argument('--external-text', type=Path)
    p.add_argument('--learning-curve-score', action='store_true')
    a = p.parse_args()
    m = json.loads(a.panel.read_text())
    external = m.get("external")
    if bool(external) != bool(a.external_text):
        raise ValueError("External manifest and local pinned text must be provided together")
    r = json.loads((a.run/"run.json").read_text())
    rev = subprocess.check_output(["git","-C",str(a.repo),"rev-parse","HEAD"],text=True).strip()
    dirty = subprocess.check_output(["git","-C",str(a.repo),"status","--porcelain","--untracked-files=no"],text=True)
    assert not dirty and rev == m["trainer_pin"] == r["trainer_sha"]
    assert sha(a.archive) == m["archive_sha256"] == r["source_archive_sha256"]
    assert r["seed"] in m.get("seeds", [m["seed"]]) and r["steps"] in m.get("checkpoint_steps",[m["steps"]]) and r["sequence_length"] == m["train_context"]
    assert r["rematerialization_policy"] == "eager" and r["attention_window"] == a.window
    assert not r["test_evaluated"] and r["reversible_tokenizer"]
    if a.eval_reset:
        assert r.get("paired_attention_reset") in (0,128)
    tok = a.run/"reversible-tokenizer/tokenizer.model"
    profile = a.run/"reversible-tokenizer/profile.json"
    weights = a.run/"model-weights-fp32.pt"
    assert sha(tok) == r["tokenizer_sha256"] and sha(profile) == r["tokenizer_profile_sha256"]
    assert sha(weights) == r["model_weights_sha256"]
    assert sha(a.run/"checkpoint.pt") == r["final_checkpoint_sha256"] != r["phase_a_checkpoint_sha256"]
    sys.path.insert(0,str(a.repo.resolve()/"src"))
    import sentencepiece as spm
    import torch
    from torch.nn.functional import cross_entropy
    from agi_ai.lm100m.model import AGI100MLM, LMConfig
    from agi_ai.reversible_codec import escape, unescape
    model = AGI100MLM(LMConfig(**json.loads((a.run/"model-config.json").read_text())),attention_window=a.window,attention_reset=a.eval_reset)
    assert model.trainable_parameter_count() == 97_632_000
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    model.eval()
    zero = None
    if a.learning_curve_score:
        assert r["planned_total_steps"] == m["planned_total_steps"] == 48
        torch.manual_seed(r["seed"])
        zero = AGI100MLM(model.config,attention_window=a.window,attention_reset=a.eval_reset).eval()
        assert state_tensor_sha256(zero) == r["trainer_initial_state_sha256"] == r["pilot_step_zero"]["state_tensor_sha256"]
    info = [norm(json.loads(line)["text"]) for split in ("train","validation")
            for line in (a.run/(split+".jsonl")).read_text().splitlines()]
    sp = spm.SentencePieceProcessor(model_file=str(tok))
    assert sp.eos_id() >= 0
    ctx, n, change = [m[k] for k in ("eval_context","scored_suffix_pieces","replace_prefix_pieces")]
    assert ctx == 512 and n == 64 and change in (383,384)
    if a.eval_reset:
        assert change + 1 <= ctx - a.eval_reset, 'EOS shifts canonical pieces by one model position'
    encoded, ledger, probes = [], [], []
    if external:
        raw = a.external_text.read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
        assert blob == external["git_blob_sha1"]
        text = raw.decode("utf-8")
        canon = norm(text)
        for fit in info:
            if canon in fit or any(canon[i:i+128] in fit for i in range(0,len(canon)-127,32)):
                raise ValueError("Sampled substantial overlap with fitting documents")
        ids = sp.encode(escape(text),out_type=int)
        assert unescape(sp.decode(ids)) == text
        starts = external["piece_starts"]
        assert starts == sorted(set(starts)) and all(t-s>=ctx for s,t in zip(starts, starts[1:]))
        for start in starts:
            assert 0 <= start and start+ctx <= len(ids)
            encoded.append(ids[start:start+ctx])
            ledger.append(dict(path=external["path"], piece_start=start, piece_end=start+ctx,
                               source_git_blob=blob, document_sha256=hashlib.sha256(raw).hexdigest()))
    else:
        with tarfile.open(a.archive,"r:gz") as arc:
            for e in m["spans"]:
                path,start,end = e["path"], e["start_byte"], e["end_byte"]
                assert path.startswith(("Doc/howto/","Doc/reference/")) and ".." not in path
                raw = arc.extractfile(f"cpython-{REV}/{path}").read()
                assert 0 <= start < end <= len(raw)
                fragment = raw[start:end]
                text = fragment.decode("utf-8")
                canon = norm(text)
                for fit in info + probes:
                    if canon in fit or any(canon[i:i+128] in fit for i in range(0,len(canon)-127,32)):
                        raise ValueError("Sampled substantial overlap")
                probes.append(canon)
                ids = sp.encode(escape(text),out_type=int)
                assert unescape(sp.decode(ids)) == text and len(ids) >= ctx
                encoded.append(ids[:ctx])
                ledger.append({**e, "excerpt_sha256":hashlib.sha256(fragment).hexdigest(),
                               "document_sha256":hashlib.sha256(raw).hexdigest()})
        assert len(encoded) == 3 and len({e["path"] for e in ledger}) == len(ledger)
    def id_hash(ids):
        return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
    output=[]
    with torch.inference_mode():
        for i, true_ids in enumerate(encoded):
            if external:
                targets=torch.tensor(true_ids[-n:])
                x=torch.tensor([[sp.eos_id(),*true_ids[:-1]]])
                logits=model(x)["logits"][0,-n:].double()
                score=float(cross_entropy(logits,targets))/math.log(2)
                assert math.isfinite(score)
                out_zero = {} if zero is None else {
                    "zero_bits_per_token": float(cross_entropy(zero(x)["logits"][0,-n:].double(),targets))/math.log(2)}
                output.append({**out_zero,**ledger[i], "true_ids_sha256":id_hash(true_ids),
                               "target_ids_sha256":id_hash(true_ids[-n:]),
                               "scored_targets":n,"true_bits_per_token":score})
                continue
            donor=(i+1)%len(encoded)
            contrary=encoded[donor][:change]+true_ids[change:]
            assert len(contrary)==len(true_ids) and contrary[change:]==true_ids[change:] and contrary!=true_ids
            targets=torch.tensor(true_ids[-n:])
            if a.eval_reset:
                assert [sp.eos_id(),*true_ids[:-1]][-a.eval_reset:] == [sp.eos_id(),*contrary[:-1]][-a.eval_reset:]
            scores=[]
            for ids in (true_ids,contrary):
                x=torch.tensor([[sp.eos_id(),*ids[:-1]]])
                logits=model(x)["logits"][0,-n:].double()
                score=float(cross_entropy(logits,targets))/math.log(2)
                assert math.isfinite(score)
                scores.append(score)
            if a.eval_reset:
                assert scores[0] == scores[1], 'distant substitution leaked across block boundaries'
            out_zero = {} if zero is None else {"zero_bits_per_token": float(cross_entropy(
                zero(torch.tensor([[sp.eos_id(),*true_ids[:-1]]]))["logits"][0,-n:].double(),targets))/math.log(2)}
            output.append({**out_zero,**ledger[i],"donor_path":ledger[donor]["path"],
                           "true_ids_sha256":id_hash(true_ids),
                           "substituted_ids_sha256":id_hash(contrary),
                           "unaltered_recent_and_target_ids_sha256":id_hash(true_ids[change:]),
                           "scored_targets":n,"true_bits_per_token":scores[0],
                           "substituted_bits_per_token":scores[1],"substitution_delta":scores[1]-scores[0]})
    report=dict(training_attention_reset=r.get("paired_attention_reset"), eval_attention_reset=a.eval_reset,
                paired_window_hashes=r.get("paired_window_hashes"),
                paired_document_index_sha256=r.get("paired_document_index_sha256"),
                paired_contained_windows=r.get("paired_contained_windows"), panel_sha256=sha(a.panel), window=a.window, seed=r["seed"], train_steps=r["steps"],
                train_targets=r["tokens_seen"], train_context=r["sequence_length"], eval_context=ctx,
                tokenizer_sha256=r["tokenizer_sha256"], tokenizer_profile_sha256=r["tokenizer_profile_sha256"],
                trainer_sha=rev, fitting_splits=r["splits"], sealed_test_scored=False,
                scope=f"Same absolute 512 input positions and 64 scored suffix pieces; donor replaces first {change} canonical pieces (EOS at input index zero). Bits/token not BPB. Context sensitivity, not a cross-domain effect.",
                documents=output)
    if a.learning_curve_score:
        report["planned_total_steps"] = r["planned_total_steps"]
        report["trainer_initial_state_sha256"] = r["trainer_initial_state_sha256"]
    if external:
        report["scope"] = "Pinned external one-chapter score only; 3 disjoint 512-piece windows with 64 exact targets; no fit/training, no publication of source text"
        report["external_source"] = {k: external[k] for k in ("repo","commit","path","git_blob_sha1","license","notice")}
    a.report.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
