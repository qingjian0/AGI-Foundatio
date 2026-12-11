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
    assert report["additional_tokens_needed_before_downsampling"] == 1_000
    assert report["existing_tokens_above_category_quotas"] == 500
    assert report["net_growth_to_target_total"] == 300
    assert report["overall_target_coverage"] == 0.85
    assert report["categories"]["math"]["tokens_above_quota"] == 300
    assert report["categories"]["zh"]["additional_tokens_needed"] == 700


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
