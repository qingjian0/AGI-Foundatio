"""Tests for the end-to-end Top-30 F1/F2 fusion path."""
from __future__ import annotations

import pytest
import torch

from agi_ai.architecture_modules import instantiate_candidate
from agi_ai.fact_slot_fusion import (
    FactSlotFusionModel,
    build_fusion_batch,
    parse_canonical_retrieval_prompt,
)
from scripts.compile_architecture_candidates import compile_candidate
from scripts.generate_architecture_candidates import generate_candidates


def _build_model(variant: str = "F1") -> FactSlotFusionModel:
    candidate = next(
        item for item in generate_candidates()
        if item["candidate_id"] == "HIE-005"
    )
    language_model = instantiate_candidate(
        compile_candidate(candidate, width_override=80)
    )
    return FactSlotFusionModel(language_model, variant=variant)


def test_parser_tracks_utf8_value_spans_and_answer_marker() -> None:
    prompt = "F:k1=abc;k2=東京;Q=k2 <A>"
    parsed = parse_canonical_retrieval_prompt(prompt)
    assert parsed.fact_keys == ("k1", "k2")
    assert parsed.query_key == "k2"
    assert [parsed.source[start:end] for start, end in parsed.value_spans] == [
        b"abc", "東京".encode("utf-8")
    ]
    assert parsed.answer_position == parsed.source.index(b"<A>")
    assert parsed.value_token_ids[1] == tuple("東京".encode("utf-8"))

def test_parser_tracks_alternate_format_byte_spans() -> None:
    prompt = "FACTS[k1=abc;k2=東京] QUERY[k2] <A>"
    parsed = parse_canonical_retrieval_prompt(prompt)
    assert parsed.fact_keys == ("k1", "k2")
    assert parsed.query_key == "k2"
    assert [parsed.source[start:end] for start, end in parsed.value_spans] == [
        b"abc", "東京".encode("utf-8")
    ]
    assert parsed.answer_position == parsed.source.index(b"<A>")


def test_fusion_forward_accepts_alternate_format_ood_prompt() -> None:
    batch = build_fusion_batch(["FACTS[k1=alpha;k2=东京] QUERY[k2] <A>"])
    model = _build_model("F1")
    outputs = model(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
    )
    assert outputs["logits"].shape == (*batch["input_ids"].shape, 256)
    assert torch.isfinite(outputs["logits"]).all()



@pytest.mark.parametrize(
    "prompt, message",
    [
        ("F:k1=abc;Q= <A>", "query key"),
        ("F:k1=abc;k1=def;Q=k1 <A>", "unique"),
        ("F:k1=;Q=k1 <A>", "non-empty"),
        ("F:k1=abc <A>", "query separator"),
        ("bad:k1=abc;Q=k1 <A>", "canonical"),
        ("F:k1=abc;;Q=k1 <A>", "non-empty"),
    ],
)
def test_parser_rejects_malformed_prompts(prompt: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_canonical_retrieval_prompt(prompt)


def test_parser_enforces_context_length() -> None:
    with pytest.raises(ValueError, match="context"):
        parse_canonical_retrieval_prompt("F:k1=abc;Q=k1 <A>", context_length=4)


def test_fusion_model_preserves_exact_129600_parameter_band() -> None:
    model = _build_model("F1")
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    assert model.language_model.trainable_parameter_count() == 105920
    assert model.retriever.trainable_parameter_count() == 21058
    assert count == 126978
    assert 123120 <= count <= 136080


def test_f1_and_f2_joint_forward_shapes_and_padding() -> None:
    prompts = [
        "F:k1=alpha;k2=东京;Q=k2 <A>",
        "F:k3=beta;Q=k9 <A>",
    ]
    batch = build_fusion_batch(prompts)
    model = _build_model("F1")
    outputs = model(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
    )
    assert outputs["logits"].shape == (*batch["input_ids"].shape, 256)
    assert outputs["slot_logits"].shape == (2, 2)
    assert outputs["slot_logits"][1, 1].item() < -1000
    assert outputs["route_logits"].shape == (2,)
    assert torch.isfinite(outputs["logits"]).all()

    f2 = _build_model("F2")
    f2_outputs = f2(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
    )
    assert f2_outputs["logits"].shape == outputs["logits"].shape
    assert sum(p.numel() for p in f2.parameters() if p.requires_grad) == 126978


def test_joint_loss_backpropagates_into_retriever_and_language_model() -> None:
    prompts = [
        "F:k1=alpha;k2=东京;Q=k2 <A>",
        "F:k3=beta;k4=delta;Q=missing <A>",
    ]
    batch = build_fusion_batch(prompts)
    model = _build_model("F1")
    outputs = model(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
    )
    labels = batch["input_ids"].clone()
    for row, source in enumerate(batch["sources"]):
        labels[row, len(source):] = -100
    losses = model.compute_loss(
        outputs,
        lm_labels=labels,
        slot_targets=torch.tensor([1, -1]),
        answerable_targets=torch.tensor([1, 0]),
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    gradients = [
        model.retriever.key_encoder.embedding.weight.grad,
        model.retriever.key_encoder.encoder.weight_ih_l0.grad,
        model.retriever.route[0].weight.grad,
        model.language_model.embedding.weight.grad,
        model.language_model.output_projection.weight.grad,
    ]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert all(gradient.abs().sum().item() > 0 for gradient in gradients)


def test_f2_copies_only_the_model_selected_source_span() -> None:
    model = _build_model("F2")
    source = b"F:k1=same;k2=same;Q=k2 <A>"
    spans = [(source.index(b"same"), source.index(b"same") + 4),
             (source.index(b"same", source.index(b"same") + 1),
              source.index(b"same", source.index(b"same") + 1) + 4)]
    outputs = {
        "route_logits": torch.tensor([3.0]),
        "slot_logits": torch.tensor([[0.0, 5.0]]),
    }
    actions = model.inference_actions(
        outputs, sources=[source], value_spans=[spans], answerable_threshold=0.5
    )
    assert actions[0]["answerable"] is True
    assert actions[0]["slot_index"] == 1
    assert actions[0]["copied_bytes"] == b"same"


def test_unknown_route_abstains_without_copy() -> None:
    model = _build_model("F2")
    outputs = {
        "route_logits": torch.tensor([-5.0]),
        "slot_logits": torch.tensor([[0.0, 5.0]]),
    }
    actions = model.inference_actions(
        outputs,
        sources=[b"source"],
        value_spans=[[(0, 1), (1, 2)]],
        answerable_threshold=0.5,
    )
    assert actions[0]["answerable"] is False
    assert actions[0]["slot_index"] == -1
    assert actions[0]["copied_bytes"] is None


def test_f1_does_not_enable_pointer_copy() -> None:
    model = _build_model("F1")
    outputs = {
        "route_logits": torch.tensor([5.0]),
        "slot_logits": torch.tensor([[0.0, 5.0]]),
    }
    actions = model.inference_actions(
        outputs,
        sources=[b"F:k1=a;k2=b;Q=k2 <A>"],
        value_spans=[[(5, 6), (11, 12)]],
        answerable_threshold=0.5,
    )
    assert actions[0]["slot_index"] == 1
    assert actions[0]["copied_bytes"] is None


def test_forward_rejects_query_key_metadata_mismatch() -> None:
    batch = build_fusion_batch(["F:k1=alpha;k2=beta;Q=k2 <A>"])
    model = _build_model("F1")
    with pytest.raises(ValueError, match="query_keys do not match"):
        model(
            batch["input_ids"],
            query_keys=["k1"],
            fact_keys=batch["fact_keys"],
            value_token_ids=batch["value_token_ids"],
            answer_positions=batch["answer_positions"],
        )


def test_forward_rejects_value_metadata_mismatch() -> None:
    batch = build_fusion_batch(["F:k1=alpha;k2=beta;Q=k2 <A>"])
    model = _build_model("F1")
    with pytest.raises(ValueError, match="value_token_ids do not match"):
        model(
            batch["input_ids"],
            query_keys=batch["query_keys"],
            fact_keys=batch["fact_keys"],
            value_token_ids=[[list(b"alpha"), list(b"wrong")]],
            answer_positions=batch["answer_positions"],
        )


def test_f2_generate_returns_selected_value_as_answer_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model("F2")
    batch = build_fusion_batch(["F:k1=alpha;k2=copy-me;Q=k2 <A>"])

    def fixed_forward(
        input_ids: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        return {
            "logits": torch.zeros((1, input_ids.shape[1], 256)),
            "slot_logits": torch.tensor([[0.0, 5.0]]),
            "route_logits": torch.tensor([5.0]),
        }

    monkeypatch.setattr(model, "forward", fixed_forward)
    answer = model.generate(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
    )
    assert answer == [b"copy-me"]


def test_f1_generate_uses_autoregressive_next_byte_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model("F1")
    batch = build_fusion_batch(["F:k1=alpha;Q=k1 <A>"])
    calls = 0

    def next_byte_forward(
        input_ids: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        nonlocal calls
        logits = torch.zeros((1, input_ids.shape[1], 256))
        logits[0, -1, 65 + calls] = 10.0
        calls += 1
        return {
            "logits": logits,
            "slot_logits": torch.tensor([[1.0]]),
            "route_logits": torch.tensor([5.0]),
        }

    monkeypatch.setattr(model, "forward", next_byte_forward)
    answer = model.generate(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
        max_new_bytes=2,
    )
    assert answer == [b"AB"]
    assert calls == 2


def test_generate_returns_unknown_bytes_when_route_abstains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model("F2")
    batch = build_fusion_batch(["F:k1=alpha;Q=missing <A>"])

    def unknown_forward(
        input_ids: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        return {
            "logits": torch.zeros((1, input_ids.shape[1], 256)),
            "slot_logits": torch.tensor([[5.0]]),
            "route_logits": torch.tensor([-5.0]),
        }

    monkeypatch.setattr(model, "forward", unknown_forward)
    answer = model.generate(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
        unknown_bytes=b"UNKNOWN",
    )
    assert answer == [b"UNKNOWN"]



def test_retrieved_context_is_injected_before_the_causal_core() -> None:
    batch = build_fusion_batch(["F:k1=alpha;k2=beta;Q=k2 <A>"])
    model = _build_model("F1")
    input_ids = batch["input_ids"]
    answer_position = batch["answer_positions"][0]
    baseline = model.language_model.forward_hidden(input_ids)
    additions = torch.zeros_like(model.language_model.embedding(input_ids))
    additions[0, answer_position + 2] = 1.0
    conditioned = model.language_model.forward_hidden(
        input_ids, input_embedding_additions=additions
    )
    assert not torch.allclose(baseline[:, -1], conditioned[:, -1])


def test_joint_forward_injects_at_the_final_answer_marker_byte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = build_fusion_batch(["F:k1=alpha;k2=beta;Q=k2 <A>"])
    model = _build_model("F1")
    captured: dict[str, torch.Tensor] = {}
    original_forward_hidden = model.language_model.forward_hidden

    def capture_forward_hidden(
        input_ids: torch.Tensor,
        *,
        input_embedding_additions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert input_embedding_additions is not None
        captured["additions"] = input_embedding_additions.detach().clone()
        return original_forward_hidden(
            input_ids, input_embedding_additions=input_embedding_additions
        )

    monkeypatch.setattr(
        model.language_model, "forward_hidden", capture_forward_hidden
    )
    model(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
    )
    active = captured["additions"].abs().sum(dim=-1)[0].nonzero().flatten().tolist()
    assert active == [batch["answer_positions"][0] + 2]



def test_f2_generate_can_match_indexed_retrieval_target_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model("F2")
    batch = build_fusion_batch(["F:k1=alpha;k2=copy-me;Q=k2 <A>"])

    def fixed_forward(
        input_ids: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        return {
            "logits": torch.zeros((1, input_ids.shape[1], 256)),
            "slot_logits": torch.tensor([[0.0, 5.0]]),
            "route_logits": torch.tensor([5.0]),
        }

    monkeypatch.setattr(model, "forward", fixed_forward)
    answer = model.generate(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
        include_slot_pointer=True,
    )
    assert answer == [b"P01Vcopy-me"]


def test_f2_indexed_generation_uses_unknown_contract_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model("F2")
    batch = build_fusion_batch(["F:k1=alpha;Q=missing <A>"])

    def unknown_forward(
        input_ids: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        return {
            "logits": torch.zeros((1, input_ids.shape[1], 256)),
            "slot_logits": torch.tensor([[5.0]]),
            "route_logits": torch.tensor([-5.0]),
        }

    monkeypatch.setattr(model, "forward", unknown_forward)
    answer = model.generate(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
        include_slot_pointer=True,
    )
    assert answer == [b"UNKNOWN"]


def test_f1_generation_stops_before_lf_terminator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_model("F1")
    batch = build_fusion_batch(["F:k1=alpha;Q=k1 <A>"])
    calls = 0

    def next_byte_forward(
        input_ids: torch.Tensor, **kwargs: object
    ) -> dict[str, torch.Tensor]:
        nonlocal calls
        logits = torch.zeros((1, input_ids.shape[1], 256))
        logits[0, -1, 65 if calls == 0 else 10] = 10.0
        calls += 1
        return {
            "logits": logits,
            "slot_logits": torch.tensor([[1.0]]),
            "route_logits": torch.tensor([5.0]),
        }

    monkeypatch.setattr(model, "forward", next_byte_forward)
    answer = model.generate(
        batch["input_ids"],
        query_keys=batch["query_keys"],
        fact_keys=batch["fact_keys"],
        value_token_ids=batch["value_token_ids"],
        answer_positions=batch["answer_positions"],
        max_new_bytes=4,
    )
    assert answer == [b"A"]
    assert calls == 2
