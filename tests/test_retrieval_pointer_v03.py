from __future__ import annotations

import pytest

from scripts.retrieval_pointer_v03 import (
    append_unknown_query,
    absent_key_for_prompt,
    format_prediction,
    parse_facts_and_query,
    parse_prediction_v03,
    target_source_span,
)


def test_multichar_key_and_32nd_fact_pointer_position():
    facts = [f"K{i:03d}=v{i}" for i in range(32)]
    prompt = f"F:{';'.join(facts)};Q=K031 <A>"
    parsed, query, _ = parse_facts_and_query(prompt)
    start, length = target_source_span(prompt, query, target_index=31)
    assert len(parsed) == 32
    assert prompt.encode("utf-8")[start:start + length].decode() == "v31"


def test_duplicate_values_are_disambiguated_by_target_key():
    prompt = "F:K000=repeat;K001=repeat;K002=東京;Q=K001 <A>"
    start, length = target_source_span(prompt, "K001", target_index=1)
    assert prompt.encode("utf-8")[start:start + length] == b"repeat"
    with pytest.raises(ValueError, match="query key"):
        target_source_span(prompt, "K000", target_index=0)


def test_utf8_offsets_are_byte_offsets_not_character_offsets():
    prompt = "FACTS[K000=猫42;K001=東京] QUERY[K001] <A>"
    start, length = target_source_span(prompt, "K001", target_index=1)
    assert prompt.encode("utf-8")[start:start + length].decode("utf-8") == "東京"
    assert length == len("東京".encode("utf-8"))


def test_unknown_query_supports_both_prompt_formats_and_is_absent():
    canonical = "F:K000=1;K001=2;Q=K001 <A>"
    alternate = "FACTS[K000=1;K001=2] QUERY[K001] <A>"
    for prompt in (canonical, alternate):
        unknown = append_unknown_query(prompt, "M9999")
        facts, query, _ = parse_facts_and_query(unknown)
        assert query == "M9999"
        assert query not in {fact.key for fact in facts}


def test_generated_unknown_keys_can_be_reserved_unique_within_a_split():
    prompts = ["F:K000=1;K001=2;Q=K001 <A>" for _ in range(8)]
    reserved = set()
    generated = []
    for prompt in prompts:
        unknown = append_unknown_query(prompt, reserved_keys=reserved)
        _, query, _ = parse_facts_and_query(unknown)
        reserved.add(query)
        generated.append(query)
    assert len(generated) == len(set(generated))


def test_unknown_key_preserves_namespace_and_key_shape():
    canonical = "F:K000=1;K001=2;Q=K001 <A>"
    alternate = "FACTS[U000=1;U001=2] QUERY[U001] <A>"
    for prompt, prefix in ((canonical, "K"), (alternate, "U")):
        absent = absent_key_for_prompt(prompt)
        assert absent.startswith(prefix)
        assert len(absent) == 4 and absent[1:].isdigit()
        assert int(absent[1:]) < 64
        facts, _, _ = parse_facts_and_query(prompt)
        assert absent not in {fact.key for fact in facts}


def test_prediction_format_covers_0_to_31_and_unknown():
    assert format_prediction(0, "猫") == "P00V猫"
    assert format_prediction(31, "東京") == "P1FV東京"
    assert parse_prediction_v03("P1FV東京") == (31, "東京")
    assert parse_prediction_v03("UNKNOWN") == (None, None)
    with pytest.raises(ValueError):
        format_prediction(32, "x")


def test_reject_duplicate_keys_and_inconsistent_target_index():
    prompt = "F:K000=1;K000=2;Q=K000 <A>"
    with pytest.raises(ValueError, match="unique"):
        parse_facts_and_query(prompt)
    prompt = "F:K000=1;K001=2;Q=K001 <A>"
    with pytest.raises(ValueError, match="index"):
        target_source_span(prompt, "K001", target_index=0)
