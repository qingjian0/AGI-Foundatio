from __future__ import annotations

import json

from scripts.deduplicate_corpus import band_keys, deduplicate, jaccard, normalize, shingles, signature


def test_normalize_and_shingles_are_stable():
    assert normalize("ＡＢＣ  Hello\nWORLD") == "abc hello world"
    assert shingles("alpha beta gamma delta epsilon") == shingles(
        "ALPHA   beta gamma delta epsilon"
    )


def test_minhash_and_bands_are_deterministic():
    tokens = shingles("alpha beta gamma delta epsilon zeta eta theta")
    assert signature(tokens) == signature(tokens)
    assert band_keys(signature(tokens)) == band_keys(signature(tokens))


def test_jaccard_exact_values():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_deduplicate_exact_and_near_duplicates(tmp_path):
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    first.write_text(
        json.dumps({"text": "alpha beta gamma delta epsilon zeta eta theta"}) + "\n",
        encoding="utf-8",
    )
    second.write_text(
        json.dumps({"text": "alpha beta gamma delta epsilon zeta eta theta"}) + "\n"
        + json.dumps({"text": "alpha beta gamma delta epsilon zeta eta theta iota"}) + "\n",
        encoding="utf-8",
    )
    output, report, db = tmp_path / "kept.jsonl", tmp_path / "rejected.jsonl", tmp_path / "index.sqlite"
    stats = deduplicate([first, second], output, report, db, threshold=0.5)
    assert stats["input_documents"] == 3
    assert stats["kept_documents"] == 1
    assert stats["exact_duplicates"] == 1
    assert stats["near_duplicates"] == 1
