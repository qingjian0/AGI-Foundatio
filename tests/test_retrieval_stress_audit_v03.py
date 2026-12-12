from scripts.audit_retrieval_stress_v03 import audit_suite


def test_audit_detects_fixed_unknown_query_shortcut():
    result = audit_suite(seed=17, examples_per_fact_count=1)
    assert result["unknown_ood_examples"] == 6
    assert result["unknown_ood_unique_query_keys"] == 6
    assert result["status"] == "PASS"
    assert not any(item["code"] == "UNKNOWN_QUERY_COLLAPSE" for item in result["findings"])
    assert result["unknown_keys_absent_from_facts"] is True
    assert result["unknown_key_namespace_matches"] is True
    assert not any(item["code"] == "UNKNOWN_KEY_NAMESPACE_SHORTCUT" for item in result["findings"])


def test_audit_confirms_assignment_and_key_ood_contracts():
    result = audit_suite(seed=29, examples_per_fact_count=4)
    assert result["train_assignment_overlap_count"] == 0
    assert result["train_key_vocab_size"] == result["assignment_ood_key_vocab_size"]
    assert result["key_ood_key_vocab_size"] > 0
    assert not any(item["severity"] == "blocker" and item["code"] != "UNKNOWN_QUERY_COLLAPSE"
                   for item in result["findings"])
