from __future__ import annotations

from scripts.run_four_fact_retrieval import FACTS, TEST_ORDERS, TRAIN_ORDERS, build_examples


def test_four_fact_train_and_heldout_permutations_are_disjoint() -> None:
    train, test = build_examples()
    assert len(FACTS) == 4
    assert len(train) == 8
    assert len(test) == 16
    assert len({item.prompt for item in train}) == len(train)
    assert len({item.prompt for item in test}) == len(test)
    assert not ({item.prompt for item in train} & {item.prompt for item in test})
    assert {item.metadata["query_key"] for item in train} == {key for key, _ in FACTS}
    assert {item.target for item in train} == {value for _, value in FACTS}
    assert all(order not in TRAIN_ORDERS for order in TEST_ORDERS)


def test_query_contains_key_but_not_answer_value() -> None:
    train, test = build_examples()
    for item in train + test:
        query = item.prompt.split("<QUERY> ", 1)[1].split(" <ANSWER>", 1)[0]
        assert query == item.metadata["query_key"]
        assert "=" not in query
        assert item.target not in query
        assert item.prompt.count("=") == 4
