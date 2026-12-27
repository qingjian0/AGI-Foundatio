"""Verify a local native pilot bundle and optionally try greedy completion."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as spm
import torch

from agi_ai.lm100m.model import AGI100MLM, LMConfig, expected_parameter_count


def verify_digest(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def load_bundle(bundle: Path, device: torch.device):
    report = json.loads((bundle / "run.json").read_text(encoding="utf-8"))
    if report.get("kind") != "short_private_technical_pilot_not_model_quality":
        raise ValueError("Not a native pilot bundle")
    weights = bundle / "model-weights-fp32.pt"
    token_file = bundle / "tokenizer.model"
    verify_digest(weights, report["model_weights_sha256"])
    verify_digest(token_file, report["tokenizer_sha256"])
    cfg = LMConfig(**json.loads((bundle / "model-config.json").read_text(encoding="utf-8")))
    parameters = expected_parameter_count(cfg)
    if parameters != report["parameters"] or not 0 < parameters <= 100_000_000:
        raise ValueError("Unexpected parameter count")
    sp = spm.SentencePieceProcessor(model_file=str(token_file))
    if sp.get_piece_size() != cfg.vocab_size or cfg.vocab_size != report["vocabulary"]:
        raise ValueError("Tokenizer and model vocabulary do not match")
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or any(
        not isinstance(value, torch.Tensor) or value.dtype != torch.float32
        for value in state.values()
    ):
        raise ValueError("Expected an FP32 weights-only state dict")
    if cfg.tie_embeddings:
        a, b = state.get("token_embedding.weight"), state.get("lm_head.weight")
        if a is None or b is None or not torch.equal(a, b):
            raise ValueError("Tied embedding and head weights do not match")
    model = AGI100MLM(cfg)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), sp, report


@torch.inference_mode()
def probe(model, tokenizer, prompt: str, max_new_tokens: int, device: torch.device):
    ids = tokenizer.encode(prompt, out_type=int)
    bos = tokenizer.bos_id()
    if bos >= 0:
        ids.insert(0, bos)
    if not ids or len(ids) + max_new_tokens > model.config.max_seq_len:
        raise ValueError("Prompt plus generated tokens must fit the model context")
    generated: list[int] = []
    for _ in range(max(1, max_new_tokens)):
        batch = torch.tensor([ids + generated], dtype=torch.long, device=device)
        logits = model(batch)["logits"][:, -1, :]
        if tuple(logits.shape) != (1, model.config.vocab_size) or not torch.isfinite(logits).all():
            raise ValueError("Invalid next-token logits")
        if not max_new_tokens:
            break
        token = int(logits.argmax(dim=-1).item())
        if token == tokenizer.eos_id():
            break
        generated.append(token)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Extracted private bundle")
    parser.add_argument("--prompt", default="Python is")
    parser.add_argument("--max-new-tokens", type=int, choices=range(17), default=0,
                        metavar="0..16", help="0 verifies a forward pass without decoding")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(args.device)
    model, tokenizer, report = load_bundle(args.bundle, device)
    ids = probe(model, tokenizer, args.prompt, args.max_new_tokens, device)
    print(json.dumps({
        "status": "verified_engineering_pilot_not_language_quality",
        "parameters": report["parameters"], "vocabulary": report["vocabulary"],
        "device": str(device), "finite_next_token_logits": True,
        "generated_token_ids": ids, "completion": tokenizer.decode(ids),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
