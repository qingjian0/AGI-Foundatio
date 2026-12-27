from __future__ import annotations

import pytest

from agi_ai.identifiability_uncertainty import estimate_identifiability_intervals


def test_intervals_cover_known_synthetic_rates() -> None:
    result = estimate_identifiability_intervals(
        [1] * 58 + [0] * 42,
        [1] * 45 + [0] * 55,
        [1] * 90 + [0] * 10,
        [1] * 10 + [0] * 90,
    )
    p_low, p_high = result["execution_probability_interval"]
    q_low, q_high = result["environment_response_probability_interval"]
    assert p_low <= 0.6 <= p_high
    assert q_low <= 0.75 <= q_high
    assert result["confidence_level"] == pytest.approx(0.95)


def test_small_samples_produce_wider_intervals() -> None:
    small = estimate_identifiability_intervals(
        [1] * 12 + [0] * 8,
        [1] * 10 + [0] * 10,
        [1] * 18 + [0] * 2,
        [1] * 2 + [0] * 18,
    )
    large = estimate_identifiability_intervals(
        [1] * 120 + [0] * 80,
        [1] * 100 + [0] * 100,
        [1] * 180 + [0] * 20,
        [1] * 20 + [0] * 180,
    )
    small_width = (
        small["execution_probability_interval"][1]
        - small["execution_probability_interval"][0]
    )
    large_width = (
        large["execution_probability_interval"][1]
        - large["execution_probability_interval"][0]
    )
    assert small_width > large_width


def test_uncertainty_that_erases_sensor_separation_is_rejected() -> None:
    # The point estimate is identifiable, but the small calibration sample
    # leaves enough uncertainty for an uninformative sensor.
    with pytest.raises(ValueError, match="includes zero sensor separation"):
        estimate_identifiability_intervals(
            [1, 0],
            [1, 0],
            [1, 1, 1, 0],
            [1, 0, 0, 0],
        )


def test_invalid_confidence_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        estimate_identifiability_intervals(
            [1, 0],
            [1, 0],
            [1, 1, 1, 0],
            [1, 0, 0, 0],
            confidence_level=1.0,
        )
