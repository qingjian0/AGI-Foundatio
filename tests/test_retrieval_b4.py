from __future__ import annotations

import pytest
import torch

from agi_ai.retrieval_segments import parse_retrieval_prompt
from scripts.run_retrieval_b4 import FactSegmentedHeads, _rename_keys
from agi_ai.benchmark import TaskExample
from scripts.run_retrieval_b4 import RetrievalExample


def test_b4_heads_score_each_fact_and_route():
    prompt = "F:A=12;B=345;C=6;Q=B <A>"
    parsed = parse_retrieval_prompt(prompt)
    hidden = torch.randn(1, len(prompt.encode()), 16)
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
