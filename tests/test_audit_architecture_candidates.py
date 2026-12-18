"""Tests for sequential real-model candidate parameter auditing."""
import json

from scripts.audit_architecture_candidates import audit_manifest


def test_audit_manifest_instantiates_candidate_and_writes_machine_readable_reports(tmp_path):
    config = {"family": "transformer_mha", "vocab_size": 32, "max_seq_len": 8,
              "hidden_size": 16, "n_layers": 1, "n_heads": 4, "ffn_hidden_size": 24}
    from agi_ai.architecture_models import build_architecture_model
    from agi_ai.architecture_search import audit_torch_model
    expected = audit_torch_model(build_architecture_model(config))["trainable_parameters"]
    candidate = {"candidate_id": "fixture-001", "family": "transformer_mha", "config": config,
                 "config_fingerprint": "fixture", "estimated_trainable_parameters": expected}
    input_path = tmp_path / "candidates.jsonl"
    input_path.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
    (tmp_path / "summary.json").write_text(
        json.dumps({"target_parameters": expected, "tolerance_pct": 2.0}), encoding="utf-8")
    output_path = tmp_path / "audit.jsonl"
    summary_path = tmp_path / "audit-summary.json"
    summary = audit_manifest(input_path, output_path, summary_path)
    row = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
    assert summary["status"] == "passed"
    assert summary["audited_candidate_count"] == 1
    assert row["actual_trainable_parameters"] == expected
    assert row["formula_match"] is True
    assert row["within_target_window"] is True
    assert json.loads(summary_path.read_text(encoding="utf-8"))["status"] == "passed"
