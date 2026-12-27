from scripts.run_explicit_kv_memory_v5_3_diagnostics import controlled_maps


def test_controlled_map_generator_respects_key_and_value_pools():
    seen_keys = ["K001", "K002", "K003", "K004", "K005", "K006"]
    seen_values = ["alpha", "bravo", "charlie", "delta"]
    rows = controlled_maps(
        17, 12, seen_keys, seen_values, set(), "test"
    )
    assert len(rows) == 12
    assert all(len(row["pairs"]) == 5 for row in rows)
    assert all(
        key in seen_keys
        for row in rows
        for key, _ in row["pairs"]
    )
    assert all(
        value in seen_values
        for row in rows
        for _, value in row["pairs"]
    )


def test_controlled_map_generator_balances_updated_and_untouched_queries():
    keys = [f"K{i:03d}" for i in range(20)]
    values = ["alpha", "bravo", "charlie", "delta"]
    rows = controlled_maps(29, 20, keys, values, set(), "test")
    updated = sum(row["query"] == row["updated_key"] for row in rows)
    assert updated == 10
    assert all(row["target"] for row in rows)


def test_controlled_map_generator_uses_disjoint_key_pool():
    unseen = [f"K{i:03d}" for i in range(500, 600)]
    rows = controlled_maps(43, 10, unseen, ["alpha", "bravo"], set(), "test")
    assert all(key in unseen for row in rows for key, _ in row["pairs"])
