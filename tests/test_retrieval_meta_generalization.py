from __future__ import annotations

from scripts.run_retrieval_meta_generalization import (
    KEYS,
    build_map_split,
)


def _map_signatures(examples):
    return {
        tuple(sorted(
            tuple(part.split("="))
            for part in examples[index].prompt.split("<FACTS> ", 1)[1]
            .split(" <QUERY>", 1)[0].split(";")
        ))
        for index in range(0, len(examples), len(KEYS))
    }


def test_meta_retrieval_splits_have_disjoint_maps_and_full_query_coverage() -> None:
    train = build_map_split(1701, 8, "train")
    ood = build_map_split(2903, 4, "ood")
    assert len(train) == 8 * len(KEYS)
    assert len(ood) == 4 * len(KEYS)
    assert 1 / len(KEYS) == 0.25
    assert _map_signatures(train).isdisjoint(_map_signatures(ood))
    for examples in (train, ood):
        for start in range(0, len(examples), len(KEYS)):
            group = examples[start : start + len(KEYS)]
            assert {item.metadata["query_key"] for item in group} == set(KEYS)
            assert len({item.target for item in group}) == len(KEYS)
            for item in group:
                query = item.prompt.split("<QUERY> ", 1)[1].split(" <ANSWER>", 1)[0]
                assert query == item.metadata["query_key"]
                assert "=" not in query
                assert item.target in item.prompt.split("<FACTS> ", 1)[1].split(" <QUERY>", 1)[0]


def test_meta_retrieval_randomized_fact_orders() -> None:
    examples = build_map_split(42, 1, "train")
    fact_orders = {
        examples[i].prompt.split("<FACTS> ", 1)[1].split(" <QUERY>", 1)[0]
        for i in range(len(KEYS))
    }
    assert len(fact_orders) > 1
