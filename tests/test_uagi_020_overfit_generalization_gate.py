from __future__ import annotations

import pytest

from agi_ai.uagi_020_overfit_generalization_gate import (
    ALWAYS_ABSTAIN_EXACT,
    PARAMETER_BUDGET,
    VARIANTS,
    interpret_fit_transfer,
)


def test_exact_foundation_budget_and_predeclared_variants() -> None:
    assert PARAMETER_BUDGET == 129_600
    assert VARIANTS == {
        "a": "a_recurrent_up_x0.1",
        "b": "b_recurrent_x0.1",
    }


def test_fit_failure_is_not_mislabeled_as_generalization_failure() -> None:
    assert interpret_fit_transfer(0.0, 0.0) == "training_fit_not_established"
    assert interpret_fit_transfer(0.79, 0.9) == "training_fit_not_established"


def test_fit_without_transfer_uses_conservative_baseline() -> None:
    assert interpret_fit_transfer(1.0, ALWAYS_ABSTAIN_EXACT) == (
        "training_fit_without_baseline_exceeding_transfer"
    )
    assert interpret_fit_transfer(1.0, 0.0) == (
        "training_fit_without_baseline_exceeding_transfer"
    )


def test_transfer_signal_is_only_preliminary() -> None:
    assert interpret_fit_transfer(0.9, 0.5) == (
        "preliminary_transfer_signal_requires_replication"
    )


@pytest.mark.parametrize(
    ("train", "ood"),
    [(-0.1, 0.5), (1.1, 0.5), (0.5, -0.1), (0.5, 1.1)],
)
def test_invalid_metrics_are_rejected(train: float, ood: float) -> None:
    with pytest.raises(ValueError):
        interpret_fit_transfer(train, ood)
