"""Tests for the external Hugging Face backbone registry."""

from scripts.benchmark_hf_backbones import MODELS


def test_smollm2_is_registered_as_small_dense_baseline() -> None:
    assert MODELS["smollm2-135m"] == "HuggingFaceTB/SmolLM2-135M"


def test_qwen_base_is_registered_as_multilingual_scale_reference() -> None:
    assert MODELS["qwen2.5-0.5b"] == "Qwen/Qwen2.5-0.5B"


def test_base_model_registry_keeps_instruction_and_base_ids_distinct() -> None:
    assert "Qwen/Qwen2.5-0.5B" in MODELS.values()
    assert "Qwen/Qwen2.5-0.5B-Instruct" not in MODELS.values()


def test_smollm2_intermediate_checkpoint_is_registered() -> None:
    assert MODELS["smollm2-135m-intermediate"] == (
        "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints"
    )
