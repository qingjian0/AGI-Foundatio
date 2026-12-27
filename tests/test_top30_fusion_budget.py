"""Tests for F0/F1/F2 parameter-matched fusion component prototypes."""
from __future__ import annotations

from scripts.audit_top30_fusion_budgets import audit_fusion_budgets


def test_f0_f1_f2_fit_129600_parameter_budget() -> None:
    result = audit_fusion_budgets()
    assert result["status"] == "PASS"
    assert result["allowed_range"] == [123120, 136080]
    variants = result["variant_results"]
    assert variants["F0"]["total_trainable_parameters"] == 132848
    assert variants["F1"]["total_trainable_parameters"] == 126978
    assert variants["F2"]["total_trainable_parameters"] == 126978
    assert variants["F1"]["joint_model_trainable_parameters"] == 126978
    assert variants["F2"]["joint_model_trainable_parameters"] == 126978
    assert all(row["within_target_tolerance"] for row in variants.values())


def test_f1_f2_are_parameter_matched_to_f0_within_five_percent() -> None:
    result = audit_fusion_budgets()
    assert result["F1_F2_within_5pct_of_F0"]
    assert result["variant_results"]["F1"]["paired_within_5pct_of_F0"]
    assert result["variant_results"]["F2"]["paired_within_5pct_of_F0"]


def test_parameter_audit_does_not_claim_fusion_capability() -> None:
    result = audit_fusion_budgets()
    assert "No retrieval accuracy" in result["claim_boundary"]
    assert "joint forward path integrated" in result["implementation_status"]["F1"]
    assert "end-to-end training pending" in result["implementation_status"]["F1"]
    assert "pointer-copy generation" in result["implementation_status"]["F2"]
    assert "end-to-end training pending" in result["implementation_status"]["F2"]
