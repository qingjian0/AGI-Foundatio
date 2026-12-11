from __future__ import annotations

import pytest

from agi_ai.retrieval_segments import parse_retrieval_prompt


def test_parser_returns_exact_fact_key_and_value_byte_spans():
    prompt = "F:A=12;B=345;C=6;Q=B <A>"
    parsed = parse_retrieval_prompt(prompt)
    raw = prompt.encode("utf-8")
    assert parsed.query_key == "B"
    assert raw[parsed.query_start:parsed.query_end] == b"B"
    assert [fact.key for fact in parsed.facts] == ["A", "B", "C"]
    assert [raw[f.value_start:f.value_end].decode() for f in parsed.facts] == [
        "12", "345", "6"
    ]
    assert parsed.facts[1].index == 1
    assert raw[parsed.facts[1].key_start:parsed.facts[1].key_end] == b"B"
    assert raw[parsed.facts[1].value_start:parsed.facts[1].value_end] == b"345"


def test_parser_handles_target_at_front_middle_and_end():
    for query in ("A", "B", "C"):
        parsed = parse_retrieval_prompt(f"F:A=12;B=34;C=56;Q={query} <A>")
        assert parsed.query_key == query
        assert len(parsed.facts) == 3


@pytest.mark.parametrize("prompt", [
    "F:A=12;A=34;Q=A <A>",
    "F:A=12;Q=Z <A>",
    "F:A=12;Q=A",
    "F:A=12;B=;Q=A <A>",
    "not a retrieval prompt",
])
def test_parser_rejects_invalid_or_duplicate_fact_records(prompt):
    with pytest.raises(ValueError):
        parse_retrieval_prompt(prompt)


def test_parser_uses_utf8_byte_offsets():
    prompt = "F:A=123;B=456;Q=B <A>"
    parsed = parse_retrieval_prompt(prompt)
    assert prompt.encode()[parsed.facts[1].value_start:parsed.facts[1].value_end] == b"456"
