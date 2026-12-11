from __future__ import annotations

from scripts.run_minimal_retrieval_fit import build_minimal_map_examples


def test_minimal_map_has_two_queries_and_two_fact_orders() -> None:
    examples = build_minimal_map_examples()
    assert len(examples) == 4
    assert len({item.prompt for item in examples}) == 4
    assert {item.metadata["query_key"] for item in examples} == {"K00", "K01"}
    assert {item.target for item in examples} == {"A", "Z"}
    assert {item.metadata["map_id"] for item in examples} == {"fixed-two-fact-map"}
    for item in examples:
        assert item.target not in item.prompt.split("<ANSWER>")[-1]
        assert "<QUERY>" in item.prompt
        assert item.prompt.endswith("<ANSWER>")


def test_minimal_map_query_does_not_contain_answer_value() -> None:
    examples = build_minimal_map_examples()
    for item in examples:
        queried_key = item.metadata["query_key"]
        assert f"{queried_key}={item.target}" in item.prompt
        assert item.prompt.count("=") == 2
