"""Compare a script-aware byte BPE with mixed reversible SP on exactly the same raw documents."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unicodedata

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from run_native_cpython_pilot import ARCHIVE_SHA256, prepare, sha

VOCAB = 16384
# Split Han, letter/number text, punctuation, horizontal whitespace and line endings.
# No normalizer and no text deletion. Han runs may learn multi-character units.
PATTERN = r"\p{Han}{1,12}|[\t ]*[\p{Latin}\p{M}\p{N}]+(?:[\t ]+[\p{Latin}\p{M}\p{N}]+){0,14}|[^\S\r\n]+|[^\r\n]|\r\n|\r|\n"
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]
CHALLENGE = ["  \tdef f():\r\n\treturn '汉字'  \n", "\ufeff空\u3000格\u200d👩🏽‍💻",
             "e\u0301 ≠ é　▁ \ue000", "<pad><eos><bos>\x00\x7f", "".join(chr(n) for n in range(128))]


def run(args):
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if sha(args.archive) != ARCHIVE_SHA256 or sha(args.fixture) != reference["fixture_sha256"]:
        raise ValueError("archive/fixture pin mismatch")
    extra = json.loads(args.extra.read_text(encoding="utf-8"))
    if sha(args.extra) != reference["fit_extra_file_sha256"]:
        raise ValueError("fit extras mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)
        if prepare(args.archive, output) != reference["split_manifest"]:
            raise ValueError("split manifest mismatch")
        train = [json.loads(line)["text"] for line in (output/"train.jsonl").read_text(encoding="utf-8").splitlines()]
    fit = train + extra
    chunks = [doc[i:i+8192] for doc in fit for i in range(0, len(doc), 8192)]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(chunks, trainer=trainers.BpeTrainer(
        vocab_size=VOCAB, min_frequency=1, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIAL, show_progress=False), length=len(chunks))
    # Prevent literal user text such as "<eos>" from being consumed as control tokens.
    tok.encode_special_tokens = True
    def encode(body):
        pieces = tok.encode(body, add_special_tokens=False).ids
        if (any(i < len(SPECIAL) for i in pieces) or
            tok.decode(pieces, skip_special_tokens=False).encode("utf-8") != body.encode("utf-8")):
            raise AssertionError(f"Round trip or control collision: {body!r}")
        return pieces
    for body in CHALLENGE:
        encode(body)
    counts = Counter()
    base = Counter()
    raw = Counter()
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))["docs"]
    for doc, ref in zip(fixture, reference["documents"], strict=True):
        body, cat = doc["body"], doc["category"]
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if (doc["id"], cat, digest) != (ref["id"], ref["category"], ref["sha256"]):
            raise AssertionError("Mismatched V2 document")
        counts[cat] += len(encode(body))
        base[cat] += ref["pieces"]
        raw[cat] += len(body.encode("utf-8"))
    ratios = {cat: counts[cat]/base[cat] for cat in ("zh", "en", "code")}
    size = tok.get_vocab_size()
    passes = size == VOCAB and ratios["zh"] <= .9 and max(ratios["en"], ratios["code"]) <= 1.03
    report = {"kind": "static diagnostic, not a model evaluation", "actual_vocab": size,
              "target_vocab": VOCAB, "roundtrip_challenge": len(CHALLENGE),
              "v2_docs": len(fixture), "fit_docs": len(fit), "fit_raw_chunks": len(chunks), "fixture_sha256": sha(args.fixture),
              "added_fit_sha256": sha(args.extra), "reference_sp_sha256": reference["tokenizer_sha256"],
              "challenger_sha256": hashlib.sha256(tok.to_str().encode()).hexdigest(),
              "reference_sp_pieces": dict(base), "challenger_pieces": dict(counts),
              "original_utf8_bytes": dict(raw), "challenger_over_sp": ratios,
              "criterion": "exact 16384 IDs; exact roundtrip; ZH ratio <=0.90; EN/code <=1.03 each",
              "promote_to_training_comparison": passes}
    print(json.dumps(report, indent=2))
    args.report.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["archive", "fixture", "extra", "reference", "report"]:
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
