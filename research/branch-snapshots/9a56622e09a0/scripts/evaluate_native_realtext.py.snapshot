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

from run_native_cpython_pilot import (
    ARCHIVE_SHA256, REV, REVERSIBLE_TRAINER_REV, sha, state_tensor_sha256,
)
from audit_native_holdouts_v2 import norm

PANEL = ("Doc/howto/logging.rst", "Doc/howto/sorting.rst", "Doc/library/decimal.rst")
WINDOW = 128
MAX_DOCUMENT_BYTES = 1536


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("repo", "archive", "training-output", "report"):
        parser.add_argument("--"+k, required=True, type=Path)
    parser.add_argument("--paired-block-policy", choices=("eager", "block-nonreentrant-v1"))
    parser.add_argument("--score-step-zero", action="store_true")
    parser.add_argument('--profiled-trainer', action='store_true')
    parser.add_argument('--preregistered-panel', type=Path)
    parser.add_argument('--architecture-window', type=int, choices=(0,64))
    args = parser.parse_args()
    if args.architecture_window is not None and (args.paired_block_policy != 'eager' or args.profiled_trainer):
        raise ValueError('Invalid evaluand architecture route')
    out = args.training_output
    repo = args.repo.resolve()
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True)
    expected = "3683a8760a859428a3a592da89d5c2d1dc4135ec" if args.paired_block_policy else REVERSIBLE_TRAINER_REV
    if args.profiled_trainer:
        if not args.paired_block_policy:
            raise ValueError('Profiled lineage requires an explicit policy')
        expected = "14ae9e1258052db41c671d7d932f589cf7f2690f"
    if args.architecture_window is not None:
        expected = "3995a33d8e20102eb354e12d0e19a0a0690b1832"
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
    if args.architecture_window is not None and run.get("attention_window") != args.architecture_window:
        raise ValueError("Unexpected trained attention window")
    if not run["reversible_tokenizer"] or run["trainer_sha"] != rev or run["test_evaluated"]:
        raise ValueError("Unexpected training lineage")
    for file, key in [(tok,"tokenizer_sha256"),(profile,"tokenizer_profile_sha256"),
                      (export,"model_weights_sha256"),(original_checkpoint,"final_checkpoint_sha256")]:
        if sha(file) != run[key]:
            raise ValueError(f"Lineage hash mismatch for {file.name}")
    uninterrupted = args.profiled_trainer and run.get("uninterrupted") is True
    if uninterrupted:
        profiles = run.get("optimizer_profiles", [])
        if (len(profiles) != 1 or profiles[0]["resume"] or profiles[0]["segment_start"] != 0
                or run["phase_a_checkpoint_sha256"] != run["final_checkpoint_sha256"]):
            raise ValueError("Uninterrupted profile evidence mismatch")
    elif not run["phase_a_checkpoint_sha256"] or run["phase_a_checkpoint_sha256"] == run["final_checkpoint_sha256"]:
        raise ValueError("No resumed checkpoint evidence")
    train_docs = [json.loads(line)["text"] for line in (out/"train.jsonl").read_text().splitlines()]
    dev_docs = [json.loads(line)["text"] for line in (out/"validation.jsonl").read_text().splitlines()]
    fitting_docs = [norm(text) for text in train_docs + dev_docs]
    # No access to stdlib2.rst or the prior sealed test token stream.
    sp = spm.SentencePieceProcessor(model_file=str(tok))
    config = LMConfig(**json.loads(config_path.read_text()))
    if args.score_step_zero:
        torch.manual_seed(run["seed"])
    kwargs = {'attention_window': args.architecture_window} if args.architecture_window is not None else {}
    model = AGI100MLM(config, **kwargs)
    if args.score_step_zero:
        observed = {"steps": 0, "training_targets": 0, "seed": run["seed"],
                    "state_tensor_sha256": state_tensor_sha256(model)}
        if observed != run.get("pilot_step_zero"):
            raise ValueError("Step-zero weights do not match the pilot's pretraining validation model")
    if sp.get_piece_size() != config.vocab_size or model.trainable_parameter_count() != 97_632_000:
        raise ValueError("Config/weight contract mismatch")
    model.eval()
    eos = sp.eos_id()
    if eos < 0:
        raise ValueError("Training boundary ID missing")

    panel = None
    if args.preregistered_panel:
        panel = json.loads(args.preregistered_panel.read_text())
        if not args.score_step_zero or panel["archive_sha256"] != ARCHIVE_SHA256:
            raise ValueError("Preregistered panel requires step-zero and the pinned archive")
        if run["seed"] not in panel["seeds"] or run["steps"] != panel["steps"]:
            raise ValueError("Unexpected preregistered seed/budget")
    entries = panel["spans"] if panel else [{"path": path, "start_byte": 0} for path in PANEL]
    if panel and (len({e["path"] for e in entries}) != len(entries) or len(entries) < 3):
        raise ValueError("Expected distinct preregistered document groups")
    prior_excerpts = []
    rows = []
    with tarfile.open(args.archive, "r:gz") as arc:
        for entry in entries:
            path, start = entry["path"], entry["start_byte"]
            if panel and (path in PANEL or ".." in path or not path.startswith(("Doc/howto/", "Doc/reference/"))):
                raise ValueError("Panel path overlaps prior diagnostics or training routes")
            raw = arc.extractfile(f"cpython-{REV}/{path}").read()
            if panel:
                end = entry["end_byte"]
                if not 0 <= start < end <= len(raw):
                    raise ValueError("Invalid preregistered absolute byte interval")
                excerpt = raw[start:end]
                if norm(raw.decode("utf-8")) in fitting_docs:
                    raise ValueError("Whole-file duplicate of fitting document")
            else:
                excerpt = b"".join(raw[:MAX_DOCUMENT_BYTES].splitlines(keepends=True)[:-1])
                end = len(excerpt)
            text = excerpt.decode("utf-8")
            n = norm(text)
            if panel:
                for old in prior_excerpts:
                    if n == old or any(n[i:i+128] in old for i in range(0,len(n)-127,32)):
                        raise ValueError("Duplicate or near-identical sampled span across panel")
                prior_excerpts.append(n)
            for d in fitting_docs:
                if n in d:
                    raise ValueError("Evaluation excerpt is contained in training/validation")
                shingles = [n[i:i+128] for i in range(0,len(n)-127,32)]
                if any(p in d for p in shingles):
                    raise ValueError("Evaluation excerpt shares a substantial exact text span")
            ids = sp.encode(escape(text), out_type=int)
            if not ids or unescape(sp.decode(ids)) != text:
                raise ValueError("Potentially lossy evaluation encoding")
            span = {"path": path, "document_sha256": hashlib.sha256(raw).hexdigest(),
                    "excerpt_sha256": hashlib.sha256(excerpt).hexdigest(),
                    "start_byte": start, "end_byte": end, "bytes": len(excerpt)}
            rows.append((span, ids))

    @torch.inference_mode()
    def score():
        results = []
        for span, ids in rows:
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
            results.append({**span, "pieces": len(ids), "windows": counts,
                            "nats": nats, "bits_per_byte": nats/(math.log(2)*span["bytes"])})
        return results

    before = score() if args.score_step_zero else None
    model.load_state_dict(torch.load(export, weights_only=True, map_location="cpu"), strict=True)
    results = score()

    if not panel:
        with torch.inference_mode():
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
        "restored_checkpoint_sha256":None if uninterrupted else run["final_checkpoint_sha256"],
        "strict_loaded_weights_sha256":run["model_weights_sha256"],
        "parameters":97_632_000,"steps":run["steps"],"training_targets":run["tokens_seen"],
        "seed":run["seed"],"sealed_test_scored":False,
        "evaluation_policy":"Each disjoint raw document prefix uses 1536-byte cap, ends on a full line; canonical reversible pieces scored in EOS-reset windows of 128. Checks sampled exact normalized 128-character spans, not semantic decontamination.",
        "eval_documents":results,
        "eval_combined_bits_per_byte":math.fsum(r["nats"] for r in results)/(math.log(2)*raw_bytes),
        "generation":None if panel else {"prompt":prompt,"completion":completion,"token_ids":generated,
                      "decoded_tokens":used,"policy":"greedy; force one non-EOS, strip incomplete trailing escape; unscored"},
        "scope":"Real English technical text, tiny CPU training budget; not formal corpus, quality or deployment evidence",
    }
    if args.architecture_window is not None:
        report['attention_window'] = args.architecture_window
    if panel:
        report['panel_manifest_sha256'] = sha(args.preregistered_panel)
        report['evaluation_policy'] = 'Preregistered absolute byte intervals; canonical EOS-reset windows, no generation. Sampled lexical overlap checks are not semantic decontamination.'
    if before is not None:
        def ledger(items):
            return [{key: val for key, val in item.items()
                     if key not in ("nats", "bits_per_byte")} for item in items]

        if ledger(before) != ledger(results):
            raise ValueError("Step-zero and final scored different spans")
        scored_ledger = {"archive_sha256": run["source_archive_sha256"],
                         "tokenizer_sha256": run["tokenizer_sha256"],
                         "tokenizer_profile_sha256": run["tokenizer_profile_sha256"],
                         "window_pieces": WINDOW, "input_only_reset_token_id": eos,
                         "scored_terminal_eos": False, "spans": ledger(results)}
        baseline_bpb = math.fsum(row["nats"] for row in before)/(math.log(2)*raw_bytes)
        report["scored_span_ledger"] = scored_ledger
        report["scored_span_ledger_sha256"] = hashlib.sha256(
            json.dumps(scored_ledger, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        report["pilot_step_zero"] = {
            **run["pilot_step_zero"], "eval_documents": before,
            "eval_combined_bits_per_byte": baseline_bpb,
            "trained_minus_step_zero_bits_per_byte": report["eval_combined_bits_per_byte"] - baseline_bpb,
            "scope": "Same diagnostic excerpts; random-init pilot control, not an architecture challenger",
        }
    args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
