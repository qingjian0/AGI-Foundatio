from __future__ import annotations

import torch

from scripts.architecture_retrieval_stress_v03 import Example
from scripts.run_retrieval_kv_slot_v01 import (
    FactSlotRetriever,
    build_splits,
    evaluate,
    run,
)


def test_shared_encoder_routes_identical_query_key_to_its_fact_slot():
    torch.manual_seed(7)
    model = FactSlotRetriever()
    model.eval()
    scores, route, raw = model(
        ["K007"],
        [["K000", "K007", "K031", "K052"]],
        torch.device("cpu"),
    )
    assert int(scores.argmax(dim=-1).item()) == 1
    assert torch.isclose(raw[0, 1], torch.tensor(1.0), atol=1e-5)
    assert float(raw[0, 1]) > float(raw[0, 0])
    assert route.shape == (1,)


def test_training_unknown_keys_are_isolated_and_paired_views_share_keys():
    train, evaluations = build_splits(seed=29, examples_per_fact_count=4)
    train_unknown = {
        row.metadata["target_key"]
        for row in train
        if row.metadata["answerable"] == "false"
    }
    heldout_unknown = {
        row.metadata["target_key"] for row in evaluations["unknown_ood"]
    }
    assert len(train_unknown) == 24
    assert len(heldout_unknown) == 24
    assert train_unknown.isdisjoint(heldout_unknown)

    def key_map(rows):
        return {
            row.sample_id.removesuffix("-unknown").rsplit("-", 1)[-1]:
                row.metadata["target_key"]
            for row in rows
            if row.metadata["answerable"] == "false"
        }

    assert key_map(evaluations["assignment_ood"]) == key_map(evaluations["format_ood"])
    for split in ("assignment_ood", "format_ood", "key_ood", "unknown_ood"):
        unknown_rows = [
            row for row in evaluations[split]
            if row.metadata["answerable"] == "false"
        ]
        keys = [row.metadata["target_key"] for row in unknown_rows]
        assert len(keys) == len(set(keys))
        for row in unknown_rows:
            facts = row.prompt.split(";Q=")[0] if ";Q=" in row.prompt else row.prompt
            assert row.metadata["target_key"] not in {
                piece.split("=", 1)[0]
                for piece in facts.replace("F:", "").replace("FACTS[", "")
                .replace("]", "").split(";")
                if "=" in piece
            }


def test_one_step_fact_slot_pilot_emits_complete_metrics_and_oracle_controls():
    result = run(
        seed=17,
        steps=1,
        batch_size=2,
        examples_per_fact_count=1,
        device_name="cpu",
    )
    assert result["schema_version"] == "retrieval-kv-slot-v01"
    assert result["arm"] == "B4_fact_slot_kv"
    assert result["protocol"]["fact_slots_per_example"] == "one per parsed key=value fact"
    assert result["train"]["examples"] == 12
    assert set(result["evaluation"]) == {
        "assignment_ood", "key_ood", "format_ood", "unknown_ood"
    }
    assert all(
        control["exact_match"] == 1.0
        for control in result["oracle_controls"].values()
        if control["examples"] > 0
    )
    for metrics in result["evaluation"].values():
        assert "answerable_exact_match" in metrics
        assert "key_localization_accuracy" in metrics
        assert "value_copy_exact_match" in metrics
        assert "false_unknown_rate" in metrics
        assert "unknown_false_accept_rate" in metrics
        assert "by_fact_count" in metrics
    assert result["optimization"]["seconds"] > 0


def test_duplicate_values_do_not_confuse_key_slot_selection_or_raw_copy():
    torch.manual_seed(11)
    model = FactSlotRetriever()
    model.eval()
    with torch.no_grad():
        model.route[0].weight.zero_()
        model.route[0].bias.zero_()
        model.route[2].weight.zero_()
        model.route[2].bias.fill_(1.0)
    row = Example(
        sample_id="duplicate-value-0001",
        split="format_ood",
        prompt="F:K007=repeat;K031=repeat;K052=other;Q=K031 <A>",
        target="P01Vrepeat",
        metadata={
            "fact_count": "3",
            "target_index": "1",
            "target_key": "K031",
            "target_value": "repeat",
            "answerable": "true",
            "format": "canonical",
            "assignment_hashes": "",
        },
    )
    metrics = evaluate(model, [row], torch.device("cpu"))
    assert metrics["answerable_exact_match"] == 1.0
    assert metrics["key_localization_accuracy"] == 1.0
    assert metrics["value_copy_exact_match"] == 1.0
