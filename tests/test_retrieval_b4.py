from __future__ import annotations

import torch

from agi_ai.retrieval_segments import parse_retrieval_prompt
from scripts.run_retrieval_b4 import FactSegmentedHeads, _rename_keys
from agi_ai.benchmark import TaskExample


def test_b4_heads_score_each_fact_and_route():
    prompt = "F:A=12;B=345;C=6;Q=B <A>"
    parsed = parse_retrieval_prompt(prompt)
    hidden = torch.randn(1, len(prompt.encode("utf-8")), 16)
    heads = FactSegmentedHeads(16)
    scores, route = heads(hidden, parsed)
    assert scores.shape == (1, 3)
    assert route.shape == (1, 2)

    # Keep the query span fixed while changing fact-key evidence. The route
    # must respond to the candidate fact set, not only to the query token.
    changed_hidden = hidden.clone()
    fact = parsed.facts[0]
    changed_hidden[:, fact.key_start:fact.key_end, :] += 3.0
    _, changed_route = heads(changed_hidden, parsed)
    assert not torch.allclose(route, changed_route)


def test_ood_key_renaming_preserves_fact_order_values_and_query_match():
    row = TaskExample(
        "retrieval_diagnostic", "ood",
        "F:A=12;B=345;C=6;Q=B <A>", "P1V345",
        {"target_index": "1", "target_value": "345", "answerable": "true"},
    )
    renamed = _rename_keys(row, 123)
    original = parse_retrieval_prompt(row.prompt)
    changed = parse_retrieval_prompt(renamed.prompt)
    assert sorted(f.value for f in original.facts) == sorted(f.value for f in changed.facts)
    assert [f.index for f in changed.facts] == list(range(len(changed.facts)))
    assert changed.query_key == changed.facts[int(renamed.metadata["target_index"])].key
    assert renamed.target == f'P{int(renamed.metadata["target_index"]):X}V{renamed.metadata["target_value"]}'
    assert [f.value for f in original.facts] != [f.value for f in changed.facts]


from scripts.run_retrieval_ablation import add_unknown_examples
from scripts.run_retrieval_diagnostic import build_retrieval_examples
import scripts.run_retrieval_b4 as b4_module


def test_unknown_examples_use_absent_keys_and_consistent_metadata():
    positives = build_retrieval_examples(17, "train", examples_per_condition=1)
    combined = add_unknown_examples(positives, seed=17)
    assert len(positives) == 27
    assert len(combined) == 54
    negatives = combined[len(positives):]
    for positive, negative in zip(positives, negatives):
        parsed = parse_retrieval_prompt(negative.prompt)
        fact_keys = {fact.key for fact in parsed.facts}
        assert parsed.query_key not in fact_keys
        assert negative.metadata["absent_query_key"] == parsed.query_key
        assert negative.metadata["answerable"] == "false"
        assert negative.metadata["target_index"] == "-1"
        assert negative.metadata["target_value"] == ""
        assert negative.target == "UNKNOWN"
        for key in ("fact_count", "target_position", "value_length"):
            assert negative.metadata[key] == positive.metadata[key]


def test_retrieval_builder_has_expected_balanced_conditions_and_disjoint_values():
    train = build_retrieval_examples(17, "train", examples_per_condition=2)
    ood = build_retrieval_examples(17, "ood", examples_per_condition=2)
    assert len(train) == len(ood) == 54
    for rows in (train, ood):
        assert {row.metadata["fact_count"] for row in rows} == {"4", "8", "12"}
        assert {row.metadata["target_position"] for row in rows} == {"front", "middle", "end"}
        assert {row.metadata["value_length"] for row in rows} == {"2", "4", "6"}
        for row in rows:
            parsed = parse_retrieval_prompt(row.prompt)
            assert len(parsed.facts) == int(row.metadata["fact_count"])
            assert len({fact.key for fact in parsed.facts}) == len(parsed.facts)
            assert parsed.query_key == parsed.facts[int(row.metadata["target_index"])].key
            assert parsed.facts[int(row.metadata["target_index"])].value == row.metadata["target_value"]
    train_values = {(row.metadata["value_length"], row.metadata["target_value"]) for row in train}
    ood_values = {(row.metadata["value_length"], row.metadata["target_value"]) for row in ood}
    assert train_values.isdisjoint(ood_values)


def test_by_condition_joint_exact_match_all_combines_answerable_and_unknown(monkeypatch):
    rows = [
        TaskExample("retrieval_diagnostic", "test", "F:A=12;B=34;C=56;D=78;Q=A <A>", "P0V12",
                    {"answerable": "true", "target_index": "0", "target_value": "12",
                     "fact_count": "4", "target_position": "front", "value_length": "2"}),
        TaskExample("retrieval_diagnostic", "test", "F:A=12;B=34;C=56;D=78;Q=E <A>", "UNKNOWN",
                    {"answerable": "false", "target_index": "-1", "target_value": "",
                     "fact_count": "4", "target_position": "front", "value_length": "2"}),
    ]
    predictions = {
        rows[0].prompt: ("P0V12", "answerable", 0, "12"),
        rows[1].prompt: ("P0V12", "answerable", 0, "12"),
    }
    monkeypatch.setattr(b4_module, "_predict",
                        lambda _model, _heads, prompt, _device: predictions[prompt])
    metrics = b4_module.evaluate(None, None, rows, torch.device("cpu"))
    bucket = metrics["by_condition"]["4/front/2"]
    assert bucket["joint_exact_match_answerable"] == 1.0
    assert bucket["unknown_accuracy"] == 0.0
    assert bucket["joint_exact_match_all"] == 0.5
