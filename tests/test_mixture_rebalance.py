import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.plan_mixture_rebalance import build_report


def _audit() -> dict:
    return {
        "target_training_tokens": 2_000,
        "actual_tokens": 1_700,
        "categories": {
            "zh": {"target_tokens": 800, "actual_tokens": 100},
            "en": {"target_tokens": 400, "actual_tokens": 300},
            "math": {"target_tokens": 200, "actual_tokens": 500},
            "code": {"target_tokens": 600, "actual_tokens": 800},
        },
    }


def test_report_computes_deficits_excesses_and_net_growth() -> None:
    report = build_report(_audit())
    assert report["current_category_token_total"] == 1_700
    assert report["additional_tokens_needed_before_downsampling"] == 800
    assert report["existing_tokens_above_category_quotas"] == 500
    assert report["net_growth_to_target_total"] == 300
    assert report["overall_target_coverage"] == 0.85
    assert report["categories"]["math"]["tokens_above_quota"] == 300
    assert report["categories"]["zh"]["additional_tokens_needed"] == 700


def test_latest_agi100m_expansion_arithmetic() -> None:
    targets = {
        "zh-general": 640_000_000,
        "en-general": 360_000_000,
        "math-logic": 200_000_000,
        "code": 240_000_000,
        "science-tech": 200_000_000,
        "books-encyclopedia": 160_000_000,
        "education-tutorials": 100_000_000,
        "other-languages": 100_000_000,
    }
    actuals = {
        "zh-general": 79_813_135,
        "en-general": 108_544_337,
        "math-logic": 534_713_359,
        "code": 154_677_095,
        "science-tech": 49_143_730,
        "books-encyclopedia": 90_232_437,
        "education-tutorials": 104_882_957,
        "other-languages": 89_909_445,
    }
    audit = {
        "target_training_tokens": 2_000_000_000,
        "actual_tokens": 1_211_916_495,
        "categories": {
            name: {"target_tokens": targets[name], "actual_tokens": actuals[name]}
            for name in targets
        },
    }
    report = build_report(audit)
    assert report["current_category_token_total"] == 1_211_916_495
    assert report["additional_tokens_needed_before_downsampling"] == 1_127_679_821
    assert report["existing_tokens_above_category_quotas"] == 339_596_316
    assert report["net_growth_to_target_total"] == 788_083_505
    assert report["declared_actual_matches_category_sum"] is True


def test_report_flags_inconsistent_declared_total() -> None:
    audit = _audit()
    audit["actual_tokens"] = 1_699
    report = build_report(audit)
    assert report["declared_actual_matches_category_sum"] is False


def test_report_requires_category_targets_to_sum_to_total() -> None:
    audit = _audit()
    audit["target_training_tokens"] = 2_100
    report = build_report(audit)
    assert report["category_targets_match_total"] is False


@pytest.mark.parametrize(
    "categories",
    [
        {},
        {"bad": {"target_tokens": 0, "actual_tokens": 1}},
        {"bad": {"target_tokens": 10, "actual_tokens": -1}},
        {"bad": {"actual_tokens": 1}},
    ],
)
def test_report_rejects_invalid_category_counts(categories: dict) -> None:
    with pytest.raises(ValueError):
        build_report({"target_training_tokens": 10, "categories": categories})


def test_cli_writes_deterministic_json(tmp_path: Path) -> None:
    source = tmp_path / "audit.json"
    output = tmp_path / "plan.json"
    source.write_text(json.dumps(_audit()), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "plan_mixture_rebalance.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "planning_only_not_training_approval"
    assert report["categories"]["en"]["target_tokens"] == 400


def test_2026_12_11_acquisition_sample_exact_token_gaps() -> None:
    targets = {
        "zh-general": 640_000_000,
        "en-general": 360_000_000,
        "math-logic": 200_000_000,
        "code": 240_000_000,
        "science-tech": 200_000_000,
        "books-encyclopedia": 160_000_000,
        "education-tutorials": 100_000_000,
        "other-languages": 100_000_000,
    }
    actuals = {
        "zh-general": 5_532_192,
        "en-general": 2_952_405,
        "math-logic": 809_748,
        "code": 7_614_316,
        "science-tech": 34_290_425,
        "books-encyclopedia": 1_792_922,
        "education-tutorials": 6_004_223,
        "other-languages": 3_042_877,
    }
    audit = {
        "target_training_tokens": 2_000_000_000,
        "actual_tokens": 62_039_108,
        "categories": {
            name: {"target_tokens": targets[name], "actual_tokens": actuals[name]}
            for name in targets
        },
    }
    report = build_report(audit)
    assert report["current_category_token_total"] == 62_039_108
    assert report["declared_actual_matches_category_sum"] is True
    assert report["overall_target_coverage"] == 0.03101955
    assert report["additional_tokens_needed_before_downsampling"] == 1_937_960_892
    assert report["existing_tokens_above_category_quotas"] == 0
    assert report["net_growth_to_target_total"] == 1_937_960_892
    assert report["categories"]["zh-general"]["additional_tokens_needed"] == 634_467_808
    assert report["categories"]["science-tech"]["additional_tokens_needed"] == 165_709_575
    assert report["categories"]["math-logic"]["additional_tokens_needed"] == 199_190_252
