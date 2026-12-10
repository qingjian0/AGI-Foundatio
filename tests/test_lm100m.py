import torch
from torch.nn import functional as F

from agi_ai.lm100m.model import AGI100MLM, LMConfig, expected_parameter_count


def test_reference_configuration_parameter_count() -> None:
    config = LMConfig()
    assert expected_parameter_count(config) == 97_632_000


def test_small_model_forward_loss_and_gradients() -> None:
    config = LMConfig(
        vocab_size=128,
        max_seq_len=32,
        n_layers=2,
        hidden_size=32,
        n_heads=4,
        ffn_hidden_size=64,
    )
    model = AGI100MLM(config)
    tokens = torch.randint(0, config.vocab_size, (2, 12))
    output = model(tokens, labels=tokens)
    assert output["logits"].shape == (2, 12, config.vocab_size)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert gradients
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)


def test_loss_uses_next_token_targets_not_same_position() -> None:
    torch.manual_seed(11)
    config = LMConfig(
        vocab_size=32,
        max_seq_len=8,
        n_layers=1,
        hidden_size=16,
        n_heads=2,
        ffn_hidden_size=32,
        dropout=0.0,
    )
    model = AGI100MLM(config).eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.inference_mode():
        output = model(tokens, labels=tokens)
        expected = F.cross_entropy(
            output["logits"][:, :-1, :].reshape(-1, config.vocab_size),
            tokens[:, 1:].reshape(-1),
        )
        same_position = F.cross_entropy(
            output["logits"][:, :-1, :].reshape(-1, config.vocab_size),
            tokens[:, :-1].reshape(-1),
        )
    torch.testing.assert_close(output["loss"], expected)
    assert not torch.isclose(output["loss"], same_position)


def test_embedding_and_lm_head_share_storage() -> None:
    config = LMConfig(
        vocab_size=64,
        max_seq_len=16,
        n_layers=1,
        hidden_size=16,
        n_heads=2,
        ffn_hidden_size=32,
    )
    model = AGI100MLM(config)
    assert model.token_embedding.weight.data_ptr() == model.lm_head.weight.data_ptr()
    assert model.trainable_parameter_count() == expected_parameter_count(config)


def test_future_tokens_do_not_change_previous_logits() -> None:
    torch.manual_seed(7)
    config = LMConfig(
        vocab_size=64,
        max_seq_len=16,
        n_layers=2,
        hidden_size=16,
        n_heads=2,
        ffn_hidden_size=32,
        dropout=0.0,
    )
    model = AGI100MLM(config).eval()
    first = torch.tensor([[1, 2, 3, 4]])
    changed_future = torch.tensor([[1, 2, 9, 8]])
    with torch.inference_mode():
        logits_a = model(first)["logits"]
        logits_b = model(changed_future)["logits"]
    torch.testing.assert_close(logits_a[:, :2], logits_b[:, :2])


def test_invalid_head_dimension_is_rejected() -> None:
    try:
        LMConfig(hidden_size=30, n_heads=4)
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("invalid head dimensions should fail")
