"""Strict-load an exported native checkpoint and evaluate disjoint pinned real text."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from run_native_cpython_pilot import ARCHIVE_SHA256, REV, REVERSIBLE_TRAINER_REV, sha
from audit_native_holdouts_v2 import norm

PANEL = ("Doc/howto/logging.rst", "Doc/howto/sorting.rst", "Doc/library/decimal.rst")
WINDOW = 128
MAX_DOCUMENT_BYTES = 1536


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("repo", "archive", "training-output", "report"):
        parser.add_argument("--"+k, required=True, type=Path)
    parser.add_argument("--paired-block-policy", choices=("eager", "block-nonreentrant-v1"))
    parser.add_argument('--profiled-trainer', action='store_true')
    args = parser.parse_args()
    out = args.training_output
    repo = args.repo.resolve()
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True)
    expected = "3683a8760a859428a3a592da89d5c2d1dc4135ec" if args.paired_block_policy else REVERSIBLE_TRAINER_REV
    if args.profiled_trainer:
        if not args.paired_block_policy:
            raise ValueError('Profiled lineage requires an explicit policy')
        expected = "14ae9e1258052db41c671d7d932f589cf7f2690f"
    if rev != expected or dirty or sha(args.archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected trainer, checkout or data archive")
    sys.path.insert(0, str(repo/"src"))
    import sentencepiece as spm
    import torch
    from torch.nn.functional import cross_entropy
    from agi_ai.lm100m.model import AGI100MLM, LMConfig
    from agi_ai.reversible_codec import escape, unescape

    run = json.loads((out/"run.json").read_text())
    tok = out/"reversible-tokenizer"/"tokenizer.model"
    profile = out/"reversible-tokenizer"/"profile.json"
    export = out/"model-weights-fp32.pt"
    original_checkpoint = out/"checkpoint.pt"
    config_path = out/"model-config.json"
    if args.paired_block_policy and run.get("rematerialization_policy") != args.paired_block_policy:
        raise ValueError("Unexpected trained policy")
    if not run["reversible_tokenizer"] or run["trainer_sha"] != rev or run["test_evaluated"]:
        raise ValueError("Unexpected training lineage")
    for file, key in [(tok,"tokenizer_sha256"),(profile,"tokenizer_profile_sha256"),
                      (export,"model_weights_sha256"),(original_checkpoint,"final_checkpoint_sha256")]:
        if sha(file) != run[key]:
            raise ValueError(f"Lineage hash mismatch for {file.name}")
    if not run["phase_a_checkpoint_sha256"] or run["phase_a_checkpoint_sha256"] == run["final_checkpoint_sha256"]:
        raise ValueError("No resumed checkpoint evidence")
    train_docs = [json.loads(line)["text"] for line in (out/"train.jsonl").read_text().splitlines()]
    dev_docs = [json.loads(line)["text"] for line in (out/"validation.jsonl").read_text().splitlines()]
    fitting_docs = [norm(text) for text in train_docs + dev_docs]
    # No access to stdlib2.rst or the prior sealed test token stream.
    sp = spm.SentencePieceProcessor(model_file=str(tok))
    config = LMConfig(**json.loads(config_path.read_text()))
    model = AGI100MLM(config)
    if sp.get_piece_size() != config.vocab_size or model.trainable_parameter_count() != 97_632_000:
        raise ValueError("Config/weight contract mismatch")
    model.load_state_dict(torch.load(export, weights_only=True, map_location="cpu"), strict=True)
    model.eval()
    eos = sp.eos_id()
    if eos < 0:
        raise ValueError("Training boundary ID missing")

    results = []
    with tarfile.open(args.archive, "r:gz") as arc, torch.inference_mode():
        for path in PANEL:
            raw = arc.extractfile(f"cpython-{REV}/{path}").read()
            excerpt = b"".join(raw[:MAX_DOCUMENT_BYTES].splitlines(keepends=True)[:-1])
            text = excerpt.decode("utf-8")
            n = norm(text)
            for d in fitting_docs:
                if n in d:
                    raise ValueError("Evaluation excerpt is contained in training/validation")
                shingles = [n[i:i+128] for i in range(0,len(n)-127,32)]
                if any(p in d for p in shingles):
                    raise ValueError("Evaluation excerpt shares a substantial exact text span")
            ids = sp.encode(escape(text), out_type=int)
            if not ids or unescape(sp.decode(ids)) != text:
                raise ValueError("Potentially lossy evaluation encoding")
            losses, counts = [], []
            for i in range(0,len(ids), WINDOW):
                target = ids[i:i+WINDOW]
                x = torch.tensor([[eos,*target[:-1]]])
                logits = model(x)["logits"][0].float()
                loss = float(cross_entropy(logits,torch.tensor(target),reduction="sum"))
                if not math.isfinite(loss) or loss < 0:
                    raise ValueError("Invalid evaluation loss")
                losses.append(loss)
                counts.append(len(target))
            nats = math.fsum(losses)
            results.append({"path":path,"document_sha256":hashlib.sha256(raw).hexdigest(),
                            "excerpt_sha256":hashlib.sha256(excerpt).hexdigest(),
                            "bytes":len(excerpt),"pieces":len(ids),"windows":counts,
                            "nats":nats,"bits_per_byte":nats/(math.log(2)*len(excerpt))})

        prompt = "A useful Python function can"
        prompt_ids = sp.encode(escape(prompt), out_type=int)
        generated = []
        for step in range(16):
            x = torch.tensor([[eos, *prompt_ids, *generated]])
            logits = model(x)["logits"][0,-1].clone()
            for bad in (sp.pad_id(),sp.unk_id(),sp.bos_id(), eos if step == 0 else -1):
                if bad >= 0:
                    logits[bad] = -torch.inf
            token = int(logits.argmax())
            if token == eos:
                break
            generated.append(token)
        # A model may finish mid-escape or mid-byte sequence. Keep the longest
        # valid decoded prefix, but log all generated IDs.
        completion = ""
        used = 0
        for i in range(len(generated),0,-1):
            try:
                merged = unescape(sp.decode(prompt_ids+generated[:i]))
            except ValueError:
                continue
            if merged.startswith(prompt) and "\ufffd" not in merged and len(merged)>len(prompt):
                completion, used = merged[len(prompt):], i
                break
        if not used:
            raise ValueError("No valid sampled continuation after strict decoding")

    raw_bytes = sum(r["bytes"] for r in results)
    report = {
        "kind":"real-pinned-text-native-training-and-evaluation-smoke",
        "source_commit":REV,"source_archive_sha256":sha(args.archive),
        "training_entry_git_sha":os.environ.get("GITHUB_SHA"),
        "training_run_id":os.environ.get("GITHUB_RUN_ID"),
        "trainer_sha":rev,"training_run_json_sha256":sha(out/"run.json"),
        "model_config_sha256":sha(config_path),"training_splits":run["splits"],
        "tokenizer_sha256":run["tokenizer_sha256"],"tokenizer_profile_sha256":run["tokenizer_profile_sha256"],
        "first_segment_checkpoint_sha256":run["phase_a_checkpoint_sha256"],
        "restored_checkpoint_sha256":run["final_checkpoint_sha256"],
        "strict_loaded_weights_sha256":run["model_weights_sha256"],
        "parameters":97_632_000,"steps":run["steps"],"training_targets":run["tokens_seen"],
        "seed":run["seed"],"sealed_test_scored":False,
        "evaluation_policy":"Each disjoint raw document prefix uses 1536-byte cap, ends on a full line; canonical reversible pieces scored in EOS-reset windows of 128. Checks sampled exact normalized 128-character spans, not semantic decontamination.",
        "eval_documents":results,
        "eval_combined_bits_per_byte":math.fsum(r["nats"] for r in results)/(math.log(2)*raw_bytes),
        "generation":{"prompt":prompt,"completion":completion,"token_ids":generated,
                      "decoded_tokens":used,"policy":"greedy; force one non-EOS, strip incomplete trailing escape; unscored"},
        "scope":"Real English technical text, tiny CPU training budget; not formal corpus, quality or deployment evidence",
    }
    args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
