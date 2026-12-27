from scripts.audit_retrieval_stress_v03 import audit_suite


def test_audit_checks_unknown_contract_in_every_split():
    result = audit_suite(seed=17, examples_per_fact_count=4)
    assert result["status"] == "PASS"
    assert result["schema_version"] == "retrieval-stress-audit-v06"
    assert "train__assignment_ood" in result["unknown_key_cross_split_overlap_counts"]
    assert "train__unknown_ood" in result["unknown_key_cross_split_overlap_counts"]
    for pair, count in result["unknown_key_cross_split_overlap_counts"].items():
        if "train" in pair.split("__"):
            assert count == 0, (pair, count)
    assert result["unknown_key_cross_split_overlap_counts"]["assignment_ood__unknown_ood"] == 24
    assert result["split_counts"] == {
        "train": 24, "assignment_ood": 24, "key_ood": 24,
        "format_ood": 24, "unknown_ood": 24,
    }
    for split in result["split_counts"]:
        assert result["unknown_query_unique_counts"][split] == result["unknown_query_counts"][split]
        assert result["unknown_keys_absent_from_facts"][split] is True
        assert result["unknown_key_shape_matches"][split] is True
        assert result["unknown_metadata_matches"][split] is True


def test_audit_confirms_assignment_and_key_ood_contracts():
    result = audit_suite(seed=29, examples_per_fact_count=4)
    assert result["train_assignment_overlap_count"] == 0
    assert result["train_key_vocab_size"] == result["assignment_ood_key_vocab_size"] == 64
    assert result["key_ood_key_vocab_size"] == 64
    assert result["status"] == "PASS"
