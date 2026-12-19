"""Reproduce a private 97.632M SentencePiece engineering pilot, not a corpus release."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="Pinned CPython snapshot tar.gz")
    parser.add_argument("--out", type=Path, required=True, help="New directory, to avoid overwrite")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--reversible", action="store_true", help="Use the separately fitted raw-text profile")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    repo, archive, out = args.repo.resolve(), args.archive.resolve(), args.out.resolve()
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True
    )
    expected_rev = REVERSIBLE_TRAINER_REV if args.reversible else TRAINER_REV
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
    actual_vocab = spm.SentencePieceProcessor(model_file=str(model_path)).get_piece_size()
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
        loss = evaluate(model, heldout(), BATCH, SEQ, device, EVAL_BATCHES, VALIDATION_SEED)
        if not math.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        return loss

    torch.manual_seed(args.seed)
    initial = AGI100MLM(LMConfig()).to(device)
    actual_parameters = sum(p.numel() for p in initial.parameters() if p.requires_grad)
    if actual_parameters != EXPECTED_PARAMETERS:
        raise ValueError(f"Unexpected parameter count: {actual_parameters}")
    baseline = eval_validation(initial)
    del initial
    checkpoint = out / "checkpoint.pt"
    half = args.steps // 2
    base_args = [
        "--tokens", out / "train.bin", "--tokens-format", "raw-int32",
        "--token-manifest", out / "train.manifest.json", "--verify-token-sha256",
        "--validation-tokens", out / "validation.bin",
        "--validation-tokens-format", "raw-int32",
        "--validation-token-manifest", out / "validation.manifest.json",
        "--checkpoint", checkpoint, "--steps", half, "--total-steps", args.steps,
        "--batch-size", BATCH, "--sequence-length", SEQ, "--eval-interval", 0,
        "--eval-batches", EVAL_BATCHES, "--device", args.device, "--seed", args.seed,
        "--require-disk-backed-tokens",
    ]
    if profile is not None:
        base_args += ["--flat-resume-profile", profile, "--flat-resume-tokenizer", model_path]
    run(repo, "pretrain_lm100m.py", *base_args, log=out / "segment-a.log")
    phase_a_sha = sha(checkpoint)
    run(repo, "pretrain_lm100m.py", *base_args, "--resume", log=out / "segment-b.log")
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tokens_seen = args.steps * BATCH * (SEQ - 1)
    if profile is not None and stored["flat_resume_contract"]["profile_sha256"] != sha(profile):
        raise RuntimeError("Checkpoint failed to bind the reversible tokenizer profile")
    if (stored["step"], stored["tokens_seen"]) != (args.steps, tokens_seen):
        raise RuntimeError("Incorrect resumed checkpoint state")
    final = AGI100MLM(LMConfig(**stored["config"]))
    final.load_state_dict(stored["model"])
    del stored
    final = final.to(device)
    end_loss = eval_validation(final)
    # Preserve tied embedding storage in the weights-only export; exclude optimizer and text.
    export = out / "model-weights-fp32.pt"
    torch.save(final.cpu().state_dict(), export)
    (out / "model-config.json").write_text(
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
        "batch_size": BATCH, "sequence_length": SEQ, "steps": args.steps, "tokens_seen": tokens_seen,
        "validation_windows": EVAL_BATCHES, "validation_nll_before": baseline,
        "validation_nll_after": end_loss, "test_evaluated": False, "documents": docs,
        "tokenizer_sha256": sha(model_path),
        "tokenizer_profile_sha256": sha(profile) if profile is not None else None,
        "reversible_tokenizer": args.reversible, "splits": {
            key: {item: value[item] for item in ("documents", "tokens", "output_sha256")}
            for key, value in manifests.items()
        },
        "phase_a_checkpoint_sha256": phase_a_sha, "final_checkpoint_sha256": sha(checkpoint),
        "model_weights_sha256": sha(export),
    }
    (out / "run.json").write_text(json.dumps(digest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in digest.items() if key != "documents"}, indent=2))


if __name__ == "__main__":
    main()
