"""Isolated experiment: can a 16K SentencePiece preserve raw text bytes?"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import sentencepiece as spm

from agi_ai.reversible_codec import ESC, ESCAPES, PROFILE_SCHEMA, escape, unescape

FIXTURE = [
    "  Lead  double space and trailing  ",
    "中文模型\t缩进，保留换行。\n第二段。",
    "def f():\n    return 1\n",
    "def f():\nreturn 1\n",
    "a\tb\r\n\tend\r\n",
    "a\tb\n\tend\n",
    "Cafe\u0301",
    "Caf\u00e9",
    "literal:\u2581\ue000\ue001\ue002\ue003\ue004\ue005;\u00a0\u2028\u2003 end",
    "中🙂\u200d🚀\r空\u000b白\u000c\u3000",
]
PAIRS = [(2, 3), (4, 5), (6, 7)]


def fit(documents, before, size):
    # Use identical raw chunk breaks for the two candidates, before any adaptation.
    chunks = (before(text[start:start + 8192])
              for text in documents for start in range(0, len(text), 8192))
    output = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=chunks, model_writer=output, model_type="bpe",
        vocab_size=size, hard_vocab_limit=False, byte_fallback=True,
        normalization_rule_name="identity", add_dummy_prefix=False,
        remove_extra_whitespaces=False, split_by_whitespace=False,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        character_coverage=1.0, shuffle_input_sentence=False, num_threads=1,
        max_sentence_length=65536, minloglevel=2,
    )
    model = output.getvalue()
    processor = spm.SentencePieceProcessor(model_proto=model)
    if processor.get_piece_size() != size:
        raise ValueError(f"Expected {size} pieces, got {processor.get_piece_size()}")
    return processor, model


def score(texts, processor, before, after):
    sequences = [processor.encode(before(text), out_type=int) for text in texts]
    total_bytes = sum(len(text.encode("utf-8")) for text in texts)
    exact = sum(after(processor.decode(ids)).encode("utf-8") == text.encode("utf-8")
                for text, ids in zip(texts, sequences, strict=True))
    n = sum(map(len, sequences))
    return {
        "documents": len(texts), "original_utf8_bytes_and_byte_tokens": total_bytes,
        "pieces_without_eos": n, "bytes_per_piece": total_bytes / n,
        "exact_byte_roundtrips": exact,
    }, sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--export-candidate", type=Path, help="Write model and profile to a new directory")
    args = parser.parse_args()
    by_split = {}
    seen = set()
    for split in ("train", "validation", "test"):
        lines = (args.data / f"{split}.jsonl").read_text(encoding="utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        if not lines:
            raise ValueError(f"Empty split: {split}")
        docs = by_split[split] = []
        for line in lines:
            record = json.loads(line)
            text = record["text"]
            if record["split"] != split or not text or text in seen:
                raise ValueError("Wrong split, empty input, or repeated document")
            seen.add(text)
            docs.append(text)
    if unescape(escape("".join(FIXTURE) + ESC)) != "".join(FIXTURE) + ESC:
        raise ValueError("Escape is not reversible")
    try:
        unescape(ESC)
    except ValueError:
        pass
    else:
        raise ValueError("Incomplete escape unexpectedly accepted")
    experiment = {}
    candidate_model = None
    def identity(text):
        return text
    for name, before, after in (("identity_control", identity, identity),
                                ("reversible_v1", escape, unescape)):
        processor, model = fit(by_split["train"], before, args.vocab_size)
        splits = {k: score(v, processor, before, after)[0] for k, v in by_split.items()}
        fixture, ids = score(FIXTURE, processor, before, after)
        fixture["pair_collisions"] = sum(ids[a] == ids[b] for a, b in PAIRS)
        marker_ids = processor.encode(before("\u2581"))
        fixture["literal_metaspace_collides_with_ascii_space"] = (
            marker_ids == processor.encode(before(" "))
        )
        fixture["literal_metaspace_output_is_ascii_space"] = (
            after(processor.decode(marker_ids)) == " "
        )
        if name == "reversible_v1":
            candidate_model = model
            if any(v["documents"] != v["exact_byte_roundtrips"] for v in splits.values()):
                raise ValueError("Candidate loses original bytes")
            if fixture["exact_byte_roundtrips"] != len(FIXTURE) or fixture["pair_collisions"]:
                raise ValueError("Candidate failed the layout fixture")
        experiment[name] = {
            "model_sha256": hashlib.sha256(model).hexdigest(),
            "vocab": processor.get_piece_size(), "splits": splits, "fixture": fixture,
        }
    if args.export_candidate:
        if candidate_model is None:
            raise RuntimeError("No verified reversible candidate")
        args.export_candidate.mkdir(parents=True, exist_ok=False)
        (args.export_candidate / "tokenizer.model").write_bytes(candidate_model)
        profile = {
            "schema_version": PROFILE_SCHEMA,
            "tokenizer_sha256": hashlib.sha256(candidate_model).hexdigest(),
            "vocab_size": args.vocab_size,
        }
        (args.export_candidate / "profile.json").write_text(
            json.dumps(profile, sort_keys=True, indent=2) + "\n", encoding="utf-8",
        )
    print(json.dumps({
        "kind": "isolated_tokenizer_experiment_not_training_integration",
        "sentencepiece_version": spm.__version__,
        "codec": {f"U+{ord(c):04X}": tag for c, tag in ESCAPES.items()},
        "train_split_only": True, "experiments": experiment,
    }, indent=2))


if __name__ == "__main__":
    main()
