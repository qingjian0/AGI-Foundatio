"""Reproduce a private 97.632M SentencePiece engineering pilot, not a corpus release."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import shutil
import sys
import tarfile
import unicodedata
from pathlib import Path

REV = "60403a5409ff2c3f3b07dd2ca91a7a3e096839c7"
ARCHIVE_SHA256 = "37c8e18b35e659da6ff4db74caea50ed4170cf66c6d51f97d22e436e338d7b5b"
TRAINER_REV = "ffda9b5dec3a4d8a91eac168e1c2ce6ce064691b"
REVERSIBLE_TRAINER_REV = "094ac0ca35f7de3f34455aac6ce00539da8f90af"
BATCH, SEQ, DEFAULT_SEED, EVAL_BATCHES = 1, 128, 17, 8
VALIDATION_SEED = 18
EXPECTED_PARAMETERS = 97_632_000
SPLITS = {"classes.rst": "validation", "stdlib2.rst": "test"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state_tensor_sha256(model):
    """Digest canonical names, dtypes, shapes and raw dense state bytes."""
    tensor_hashes = {}
    for name, value in sorted(model.state_dict().items()):
        raw = value.detach().cpu().contiguous()
        metadata = (str(raw.dtype), list(raw.shape))
        digest = hashlib.sha256(json.dumps(metadata, separators=(",", ":")).encode())
        digest.update(bytes(1))
        digest.update(memoryview(raw.numpy()).cast("B"))
        tensor_hashes[name] = digest.hexdigest()
    return hashlib.sha256(
        json.dumps(tensor_hashes, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def normalized_hash(text):
    folded = " ".join(unicodedata.normalize("NFKC", text).split())
    return hashlib.sha256(folded.encode()).hexdigest()


def prepare(archive, output):
    prefix = f"cpython-{REV}"
    rows = {key: [] for key in ("train", "validation", "test")}
    normalized_hashes = set()
    with tarfile.open(archive, "r:gz") as package:
        license_data = package.extractfile(prefix + "/LICENSE").read()
        for member in sorted(package.getmembers(), key=lambda entry: entry.name):
            file = Path(member.name)
            if not member.isfile() or file.parent.as_posix() != prefix + "/Doc/tutorial":
                continue
            if file.suffix != ".rst" or file.name == "index.rst":
                continue
            original = package.extractfile(member).read()
            text = original.decode("utf-8")
            key = normalized_hash(text)
            if key in normalized_hashes:
                raise ValueError(f"Duplicate document: {member.name}")
            normalized_hashes.add(key)
            split = SPLITS.get(file.name, "train")
            rows[split].append({
                "record_id": "cpython-tutorial-" + file.stem, "text": text, "split": split,
                "source_id": "python/cpython", "dataset_revision": REV,
                "declared_license": "PSF-2.0", "primary_category": "education-tutorials",
                "document_url": f"https://github.com/python/cpython/blob/{REV}/Doc/tutorial/{file.name}",
                "content_sha256": hashlib.sha256(original).hexdigest(),
            })
    if [len(rows[name]) for name in ("train", "validation", "test")] != [14, 1, 1]:
        raise ValueError("Unexpected document split; archive must be pinned CPython 3.13.0")
    (output / "LICENSE-CPython.txt").write_bytes(license_data)
    for split, selected in rows.items():
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected),
            encoding="utf-8",
        )
    return {
        split: [{"id": entry["record_id"], "raw_sha256": entry["content_sha256"]} for entry in entries]
        for split, entries in rows.items()
    }


def run(repo, name, *args, log=None):
    command = [sys.executable, str(repo / "scripts" / name), *map(str, args)]
    # Keep installed site packages and put the pinned repository's src first.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        filter(None, [str(repo / "src"), os.environ.get("PYTHONPATH")])
    ))
    result = subprocess.run(command, env=env, cwd=repo, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, check=False)
    if log is not None:
        log.write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stdout[-8000:])
    print("\n".join(result.stdout.splitlines()[-4:]), flush=True)


# Authored solely for this diagnostic, outside the pinned tutorial.
DIAGNOSTIC_DOCUMENTS = {
    "zh": (
        "潮水退去以后，孩子们沿着礁石捡拾彩色贝壳。",
        "值夜的园丁把温室门留了一条缝，让冷空气缓缓流过。",
        "两把旧钥匙编号不同，只有第二把能打开蓝色木箱。",
    ),
    "en": (
        "The tide receded before breakfast, revealing thin lines of mica in the sand.",
        "After checking the gauge twice, Mira left a note for the next shift.",
        "A paper bridge buckled under the third stone but held the first two.",
    ),
    "code": (
        "def last_even(values):\n    for item in reversed(values):\n        if item % 2 == 0:\n            return item\n    return None\n",
        "def pulse_edges(bits):\n    return sum(a != b for a, b in zip(bits, bits[1:]))\n",
        "def collect_labels(rows):\n    labels = set()\n    for row in rows:\n        if row.get('active'):\n            labels.add(row['label'])\n    return sorted(labels)\n",
    ),
}


def prepare_diagnostic(processor, out):
    from agi_ai.reversible_codec import escape, unescape

    old_documents = {
        row["text"]
        for split in ("train", "validation", "test")
        for line in (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        if line and (row := json.loads(line))
    }
    if processor.eos_id() < 0:
        raise ValueError("Diagnostic reset needs the training tokenizer's EOS ID")
    result = {}
    seen = set()
    for category, documents in DIAGNOSTIC_DOCUMENTS.items():
        result[category] = []
        for doc in documents:
            if doc in seen or any(doc in existing for existing in old_documents):
                raise ValueError("Diagnostic document is duplicated or in the pinned corpus")
            seen.add(doc)
            raw = doc.encode("utf-8")
            ids = processor.encode(escape(doc), out_type=int)
            if not ids or len(ids) > SEQ or unescape(processor.decode(ids)) != doc:
                raise ValueError("Diagnostic needs a reversible, untruncated encoding")
            result[category].append((hashlib.sha256(raw).hexdigest(), len(raw), ids))
    return result


def score_diagnostic(model, processor, documents, device):
    import torch
    from torch.nn.functional import cross_entropy

    scores = {}
    model.eval()
    with torch.inference_mode():
        for category, rows in documents.items():
            units = []
            for doc_sha, byte_count, ids in rows:
                # EOS is the same boundary token used between training documents.
                # It is input-only; score every content piece but no terminal EOS.
                inputs = torch.tensor([[processor.eos_id(), *ids[:-1]]], device=device)
                targets = torch.tensor(ids, device=device)
                logits = model(inputs)["logits"][0].float()
                nats = float(cross_entropy(logits, targets, reduction="sum"))
                if not math.isfinite(nats) or nats < 0:
                    raise ValueError("Invalid diagnostic NLL")
                units.append({"sha256": doc_sha, "bytes": byte_count, "tokens": len(ids), "nats": nats})
            scores[category] = {
                "documents": units,
                "bits_per_byte": math.fsum(u["nats"] for u in units) /
                                 (math.log(2) * sum(u["bytes"] for u in units)),
            }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="Pinned CPython snapshot tar.gz")
    parser.add_argument("--out", type=Path, required=True, help="New directory, to avoid overwrite")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--reversible", action="store_true", help="Use the separately fitted raw-text profile")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument('--paired-block-policy', choices=('eager','block-nonreentrant-v1'))
    parser.add_argument("--authored-diagnostic", action="store_true")
    parser.add_argument("--record-step-zero", action="store_true",
                        help="Bind the pilot's randomly initialized validation model")
    parser.add_argument("--profile-optimizer", action="store_true")
    parser.add_argument("--profile-sequence", type=int)
    parser.add_argument("--profile-warmup-steps", type=int, default=2)
    parser.add_argument("--uninterrupted", action="store_true")
    parser.add_argument("--architecture-window", type=int, choices=(0,64))
    parser.add_argument('--paired-reset', type=int, choices=(0,128))
    parser.add_argument('--document-contained-pair', action='store_true')
    parser.add_argument('--learning-curve', action='store_true')
    args = parser.parse_args()
    if args.learning_curve and not (args.steps == 48 and args.document_contained_pair and
                                      args.paired_reset == 0 and args.record_step_zero and
                                      not args.profile_optimizer):
        parser.error('Learning curve is 48 planned steps, full contained 512, with step-zero provenance')
    if args.document_contained_pair and args.paired_reset is None:
        parser.error('contained pairing requires explicit --paired-reset')
    if args.paired_reset is not None and (args.architecture_window != 0 or args.profile_optimizer):
        parser.error('Paired reset uses explicit full window, no profiling')
    if args.architecture_window is not None and (
            args.paired_block_policy != "eager" or args.profile_optimizer):
        parser.error("Window comparison requires eager paired policy without profiler")
    if args.profile_sequence is not None and (not args.profile_optimizer or not 2 <= args.profile_sequence <= 2048):
        parser.error('--profile-sequence requires profiling and a length from 2 to 2048')
    sequence_length = 512 if args.paired_reset is not None else (args.profile_sequence or SEQ)
    if args.profile_optimizer and not args.paired_block_policy:
        parser.error("--profile-optimizer requires an explicit --paired-block-policy")
    if args.uninterrupted and not args.profile_optimizer:
        parser.error("--uninterrupted is available only for the explicit profiling route")
    if args.authored_diagnostic and not args.reversible:
        parser.error("--authored-diagnostic requires --reversible")
    repo, archive, out = args.repo.resolve(), args.archive.resolve(), args.out.resolve()
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    expected_rev = REVERSIBLE_TRAINER_REV if args.reversible else TRAINER_REV
    if args.paired_block_policy:
        if not args.reversible:
            raise ValueError('Paired block policy requires reversible tokenizer')
        expected_rev = '3683a8760a859428a3a592da89d5c2d1dc4135ec'
    if args.profile_optimizer:
        expected_rev = "14ae9e1258052db41c671d7d932f589cf7f2690f"
    if args.architecture_window is not None:
        expected_rev = "3995a33d8e20102eb354e12d0e19a0a0690b1832"
    if args.paired_reset is not None:
        expected_rev = "0816ba77cde5a35330d97d253ba99a37c5cc6ebd"
    if args.document_contained_pair:
        expected_rev = "cead61c4ab68d7aa294f28d4544b190739c147f6"
    if args.learning_curve:
        expected_rev = "4c83a9867d6d09ac0c72a305e7b1d0e778b1dfc8"
    if actual != expected_rev or dirty:
        raise ValueError(f"Expected clean trainer revision {expected_rev}")
    if args.steps < 4 or args.steps % 2:
        raise ValueError("--steps must be even and at least four")
    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, str(repo / "scripts"))

    import sentencepiece as spm
    import torch
    from agi_ai.lm100m.model import AGI100MLM, LMConfig
    from pretrain_lm100m import evaluate

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no device is available; not falling back")
    out.mkdir(parents=True, exist_ok=False)
    if sha(archive) != ARCHIVE_SHA256:
        raise ValueError("CPython archive SHA-256 does not match the pinned input")
    docs = prepare(archive, out)
    profile = None
    if args.reversible:
        bundle = out / "reversible-tokenizer"
        run(repo, "experiment_reversible_sentencepiece.py", "--data", out,
            "--export-candidate", bundle, log=out / "tokenizer.log")
        model_path = bundle / "tokenizer.model"
        profile = bundle / "profile.json"
    else:
        tok = out / "tokenizer"
        run(repo, "train_tokenizer.py", "--input", out / "train.jsonl",
            "--model-prefix", tok, "--vocab-size", 16384, log=out / "tokenizer.log")
        model_path = tok.with_suffix(".model")
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    actual_vocab = processor.get_piece_size()
    diagnostics = prepare_diagnostic(processor, out) if args.authored_diagnostic else None
    if actual_vocab != 16384:
        raise RuntimeError(f"Tokenizer got {actual_vocab} pieces, expected 16384")
    manifests = {}
    encode_profile = ("--reversible-profile", profile) if profile is not None else ()
    for split in docs:
        base = out / split
        run(repo, "encode_corpus.py", "--input", base.with_suffix(".jsonl"), "--tokenizer",
            model_path, "--output", base.with_suffix(".bin"), "--manifest",
            base.with_suffix(".manifest.json"), "--storage-format", "raw-int32", *encode_profile)
        manifests[split] = json.loads(base.with_suffix(".manifest.json").read_text())

    def heldout():
        path = out / "validation.bin"
        return torch.from_file(str(path), shared=False, size=manifests["validation"]["tokens"],
                               dtype=torch.int32)

    def eval_validation(model):
        loss = evaluate(model, heldout(), BATCH, sequence_length, device, EVAL_BATCHES, VALIDATION_SEED)
        if not math.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        return loss

    torch.manual_seed(args.seed)
    arch_kwargs = ({"attention_window": args.architecture_window}
                   if args.architecture_window is not None else {})
    if args.paired_reset is not None:
        arch_kwargs['attention_reset'] = args.paired_reset
    initial = AGI100MLM(LMConfig(), **arch_kwargs).to(device)
    actual_parameters = sum(p.numel() for p in initial.parameters() if p.requires_grad)
    if actual_parameters != EXPECTED_PARAMETERS:
        raise ValueError(f"Unexpected parameter count: {actual_parameters}")
    initial_digest = state_tensor_sha256(initial) if args.record_step_zero else None
    baseline = eval_validation(initial)
    before_diagnostic = score_diagnostic(initial, processor, diagnostics, device) if diagnostics else None
    del initial
    checkpoint = out / "checkpoint.pt"
    half = 6 if args.learning_curve else (args.steps if args.uninterrupted else args.steps // 2)
    base_args = [
        "--tokens", out / "train.bin", "--tokens-format", "raw-int32",
        "--token-manifest", out / "train.manifest.json", "--verify-token-sha256",
        "--validation-tokens", out / "validation.bin",
        "--validation-tokens-format", "raw-int32",
        "--validation-token-manifest", out / "validation.manifest.json",
        "--checkpoint", checkpoint, "--steps", half, "--total-steps", args.steps,
        "--batch-size", BATCH, "--sequence-length", sequence_length, "--eval-interval", 0,
        "--eval-batches", EVAL_BATCHES, "--device", args.device, "--seed", args.seed,
        "--require-disk-backed-tokens",
    ]
    if profile is not None:
        base_args += ["--flat-resume-profile", profile, "--flat-resume-tokenizer", model_path]
    if args.paired_block_policy == 'block-nonreentrant-v1':
        base_args += ['--rematerialize-blocks']
    if args.architecture_window is not None:
        base_args += ['--attention-window', args.architecture_window]
    if args.paired_reset is not None:
        base_args += ['--paired-attention-reset', args.paired_reset]
    if args.document_contained_pair:
        base_args += ['--paired-document-contained']
    if args.learning_curve:
        base_args += ['--record-initial-state-digest']
    def profile_args(segment):
        return (["--profile-optimizer-json", out/f"profile-{segment}.json",
                 "--profile-warmup-steps", args.profile_warmup_steps]
                if args.profile_optimizer else [])

    run(repo, "pretrain_lm100m.py", *base_args, *profile_args("a"), log=out / "segment-a.log")
    phase_a_sha = sha(checkpoint)
    if not args.uninterrupted:
        run(repo, "pretrain_lm100m.py", *base_args, *profile_args("b"), "--resume", log=out / "segment-b.log")
    def export_stage(steps, stage_out, stage_checkpoint):
        stored = torch.load(stage_checkpoint, map_location="cpu", weights_only=True)
        tokens_seen = steps * BATCH * (sequence_length - 1 - (3 if args.paired_reset is not None else 0))
        if profile is not None and stored["flat_resume_contract"]["profile_sha256"] != sha(profile):
            raise RuntimeError("Checkpoint failed to bind the reversible tokenizer profile")
        if (stored["step"], stored["tokens_seen"]) != (steps, tokens_seen):
            raise RuntimeError("Incorrect resumed checkpoint state")
        if args.architecture_window is not None and stored.get("attention_window") != args.architecture_window:
            raise ValueError("Actual trainer window differs")
        final = AGI100MLM(LMConfig(**stored["config"]), **arch_kwargs)
        final.load_state_dict(stored["model"])
        if args.learning_curve:
            if (stored["total_steps"] != 48 or stored["initial_state_tensor_sha256"] != initial_digest
                or stored["scheduler"]["last_epoch"] != steps
                or {int(v["step"]) for v in stored["optimizer"]["state"].values()} != {steps}):
                raise ValueError("Learning curve horizon, initialization or optimizer lineage mismatch")
        stored_policy = stored.get("rematerialization_policy")
        stored_reset = stored.get("paired_attention_reset")
        stored_windows = stored.get("paired_window_hashes")
        stored_contained = stored.get("paired_contained_windows")
        index_hash = stored.get("paired_document_index_sha256")
        del stored
        final = final.to(device)
        end_loss = eval_validation(final)
        after_diagnostic = score_diagnostic(final, processor, diagnostics, device) if diagnostics else None
        # Preserve tied embedding storage in the weights-only export; exclude optimizer and text.
        export = stage_out / "model-weights-fp32.pt"
        torch.save(final.cpu().state_dict(), export)
        (stage_out / "model-config.json").write_text(
            json.dumps(final.config.__dict__, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        digest = {
            "kind": "short_private_technical_pilot_not_model_quality",
            "trainer_sha": actual, "source_sha": REV,
            "source_archive_sha256": sha(archive), "source_licenses": ["PSF-2.0", "0BSD examples"],
            "source_url": f"https://github.com/python/cpython/tree/{REV}/Doc/tutorial",
            "torch": torch.__version__, "sentencepiece": spm.__version__,
            "python": sys.version.split()[0], "device": str(device),
            "seed": args.seed, "validation_seed": VALIDATION_SEED, "parameters": actual_parameters, "vocabulary": actual_vocab,
            "batch_size": BATCH, "sequence_length": sequence_length, "steps": steps, "tokens_seen": tokens_seen,
            "validation_windows": EVAL_BATCHES, "validation_nll_before": baseline,
            "validation_nll_after": end_loss, "test_evaluated": False, "documents": docs,
            "tokenizer_sha256": sha(model_path),
            "tokenizer_profile_sha256": sha(profile) if profile is not None else None,
            "reversible_tokenizer": args.reversible, "splits": {
                key: {item: value[item] for item in ("documents", "tokens", "output_sha256")}
                for key, value in manifests.items()
            },
            "phase_a_checkpoint_sha256": phase_a_sha, "final_checkpoint_sha256": sha(stage_checkpoint),
            "model_weights_sha256": sha(export),
        }
        if args.paired_block_policy:
            if stored_policy != args.paired_block_policy:
                raise ValueError('Actual trainer did not persist requested policy')
            digest['rematerialization_policy'] = stored_policy
        if args.learning_curve:
            digest['planned_total_steps'] = 48
            digest['trainer_initial_state_sha256'] = initial_digest
        if args.record_step_zero:
            digest["pilot_step_zero"] = {
                "steps": 0, "training_targets": 0, "seed": args.seed,
                "state_tensor_sha256": initial_digest,
            }
        if args.architecture_window is not None:
            digest['attention_window'] = args.architecture_window
        if args.paired_reset is not None:
            if stored_reset != args.paired_reset or len(stored_windows) != steps:
                raise ValueError("Paired reset checkpoint lost policy or window ledger")
            digest['paired_attention_reset'] = stored_reset
            digest['paired_window_hashes'] = stored_windows
        if args.document_contained_pair:
            if len(stored_contained) != steps or index_hash != manifests['train']['document_index_sha256']:
                raise ValueError("Contained checkpoint lacks exact document evidence")
            digest['paired_document_index_sha256'] = index_hash
            digest['paired_contained_windows'] = stored_contained
        if args.profile_optimizer:
            digest['optimizer_profiles'] = [json.loads((out/f"profile-{part}.json").read_text())
                                            for part in ("a",) if args.uninterrupted] if args.uninterrupted else [
                                                json.loads((out/f"profile-{part}.json").read_text())
                                                for part in ("a", "b")]
            digest['uninterrupted'] = args.uninterrupted
        if diagnostics:
            digest["authored_diagnostic"] = {
                "scope": "nine small authored examples; not natural-language or code ability evidence",
                "policy": "reset with input-only EOS; all canonical pieces scored; no terminal EOS",
                "before": before_diagnostic, "after": after_diagnostic,
            }
        (stage_out / "run.json").write_text(json.dumps(digest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in digest.items() if key != "documents"}, indent=2))

    if args.learning_curve:
        stage = out / "step12"
        stage.mkdir()
        for name in ("train.jsonl","validation.jsonl","reversible-tokenizer"):
            (stage/name).symlink_to(out/name)
        shutil.copyfile(checkpoint, stage/"checkpoint.pt")
        export_stage(12,stage,stage/"checkpoint.pt")
        continuation = list(base_args)
        continuation[continuation.index("--steps")+1] = 36
        run(repo, "pretrain_lm100m.py", *continuation, "--resume", log=out/"segment-c.log")
    export_stage(args.steps,out,checkpoint)


if __name__ == "__main__":
    main()
