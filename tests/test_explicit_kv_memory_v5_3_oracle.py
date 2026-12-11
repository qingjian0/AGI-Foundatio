from scripts.run_explicit_kv_memory_v5_3_diagnostics import controlled_maps


def test_oracle_eval_fixture_has_four_unique_initial_slots_and_one_update():
    rows = controlled_maps(
        17,
        20,
        [f"K{i:03d}" for i in range(20)],
        ["alpha", "bravo", "charlie", "delta"],
        set(),
        "oracle-test",
    )
    for row in rows:
        initial = row["pairs"][:-1]
        keys = [key for key, _ in initial]
        assert len(keys) == 4
        assert len(set(keys)) == 4
        assert row["updated_key"] in keys
        assert row["query"] in keys
        assert len(row["pairs"]) == 5


def test_oracle_eval_fixture_balances_updated_and_untouched_queries():
    rows = controlled_maps(
        29,
        20,
        [f"K{i:03d}" for i in range(20)],
        ["alpha", "bravo", "charlie", "delta"],
        set(),
        "oracle-test",
    )
    assert sum(row["query"] == row["updated_key"] for row in rows) == 10
