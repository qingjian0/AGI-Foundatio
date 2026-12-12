from scripts.architecture_retrieval_stress_v03 import (
    FACT_COUNTS,
    build_suite,
    parse_prompt,
    run_contract,
    symbolic_lookup,
)


def test_stress_suite_covers_32_facts_and_multichar_keys():
    suite = build_suite(seed=17, examples_per_fact_count=1)
    assert set(FACT_COUNTS) == {4, 8, 12, 16, 24, 32}
    row = next(row for row in suite["assignment_ood"] if row.metadata["fact_count"] == "32")
    facts, query = parse_prompt(row.prompt)
    assert len(facts) == 32
    assert all(key.startswith("K") and len(key) == 4 for key, _ in facts)
    assert query in {key for key, _ in facts}


def test_assignment_ood_uses_seen_keys_but_disjoint_key_value_pairs():
    suite = build_suite(seed=29, examples_per_fact_count=2)
    train = {
        pair for row in suite["train"]
        for pair in row.metadata["assignment_hashes"].split(",")
    }
    ood = {
        pair for row in suite["assignment_ood"]
        for pair in row.metadata["assignment_hashes"].split(",")
    }
    train_keys = {key for row in suite["train"] for key, _ in parse_prompt(row.prompt)[0]}
    ood_keys = {key for row in suite["assignment_ood"] for key, _ in parse_prompt(row.prompt)[0]}
    assert train_keys == ood_keys
    assert train.isdisjoint(ood)


def test_format_ood_preserves_assignment_and_target_but_changes_surface_form():
    suite = build_suite(seed=43, examples_per_fact_count=1)
    original = suite["assignment_ood"][0]
    shifted = suite["format_ood"][0]
    assert original.target == shifted.target
    assert original.metadata["assignment_hashes"] == shifted.metadata["assignment_hashes"]
    assert original.prompt != shifted.prompt
    assert symbolic_lookup(shifted) == shifted.target


def test_unknown_ood_is_absent_key_and_symbolic_baseline_abstains():
    suite = build_suite(seed=71, examples_per_fact_count=1)
    for row in suite["unknown_ood"]:
        _, query = parse_prompt(row.prompt)
        facts, _ = parse_prompt(row.prompt)
        assert query[:-3] == facts[0][0][:-3]
        assert len(query) == len(facts[0][0])
        assert query[-3:].isdigit() and int(query[-3:]) < 64
        assert query not in {key for key, _ in facts}
        assert symbolic_lookup(row) == "UNKNOWN"
        assert row.target == "UNKNOWN"
    unknown_keys = [parse_prompt(row.prompt)[1] for row in suite["unknown_ood"]]
    assert len(unknown_keys) == len(set(unknown_keys))


def test_utf8_values_copy_exactly_and_controls_score_perfect():
    result = run_contract(seed=101, examples_per_fact_count=1)
    suite = build_suite(seed=101, examples_per_fact_count=1)
    assert any(any(ord(char) > 127 for _, value in parse_prompt(row.prompt)[0] for char in value)
               for row in suite["assignment_ood"])
    assert result["status"] == "PASS"
    assert result["assignment_overlap_count"] == 0
    assert all(
        split["symbolic_lookup"]["exact_match"] == 1.0
        and split["oracle_locator_copy"]["exact_match"] == 1.0
        for split in result["baseline_results"].values()
    )
