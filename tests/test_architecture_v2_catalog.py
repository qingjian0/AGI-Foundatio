from __future__ import annotations

import json

from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.generate_architecture_candidates_v2 import generate_candidates_v2, _runtime_signature


def _compiled_signature(row: dict) -> str:
    graph = row["compiled_graph"]
    payload = {
        "family": row["family"],
        "width": graph["width"],
        "depth": graph["depth"],
        "context_length": graph["context_length"],
        "components": graph["components"],
        "runtime_state": graph["runtime_state"],
    }
    return json.dumps(payload, sort_keys=True)


def test_v2_has_100_unique_ids_and_ten_per_family() -> None:
    rows = generate_candidates_v2()
    assert len(rows) == 100
    assert len({row["candidate_id"] for row in rows}) == 100
    assert {row["catalog_version"] for row in rows} == {"arch-search-v2"}
    assert all(row["factors"]["policy"] == "adaptive_depth" for row in rows if row["family"] == "dynamic_compute" and row["factors"]["gate"] == "token_router")
    assert {family: sum(row["family"] == family for row in rows) for family in {r["family"] for r in rows}} == {
        family: 10 for family in {r["family"] for r in rows}
    }


def test_v2_runtime_factor_signatures_are_disjoint_from_v1() -> None:
    v1 = generate_candidates()
    v2 = generate_candidates_v2()
    def signature(row: dict) -> str:
        return _runtime_signature(row["family"], row["factors"])

    assert {signature(row) for row in v1}.isdisjoint({signature(row) for row in v2})


def test_v2_candidates_compile_with_existing_runtime_factor_schema() -> None:
    compiled = compile_portfolio(generate_candidates_v2(), match_budget=False)
    assert len(compiled) == 100
    assert all(row["compiled_graph"]["parameter_count"] > 0 for row in compiled)


def test_budget_calibrated_v2_graphs_are_unique_and_disjoint_from_v1() -> None:
    v1 = compile_portfolio(generate_candidates())
    v2 = compile_portfolio(generate_candidates_v2())
    v1_signatures = {_compiled_signature(row) for row in v1}
    v2_signatures = [_compiled_signature(row) for row in v2]
    assert len(v2_signatures) == 100
    assert len(set(v2_signatures)) == 100
    assert set(v2_signatures).isdisjoint(v1_signatures)
