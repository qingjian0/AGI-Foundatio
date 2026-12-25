"""Instantiate every registered Top-30 candidate and audit its executable graph.

This is an implementation census, not training and not a capability benchmark.
It records compiler formula counts separately from actual PyTorch parameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.generate_architecture_candidates_v2 import generate_candidates_v2
from scripts.validate_top30_registry import validate_registry

REGISTRY = ROOT / "experiments/architecture-search/top30-unified-registry-v1.json"


def build_catalogs() -> dict[str, list[dict[str, Any]]]:
    return {
        "arch-search-v1": compile_portfolio(generate_candidates()),
        "arch-search-v2": compile_portfolio(generate_candidates_v2()),
    }


def run_census(registry: dict[str, Any], smoke_length: int = 16) -> dict[str, Any]:
    validate_registry(registry)
    if smoke_length < 2:
        raise ValueError("smoke_length must be >= 2")
    catalogs = build_catalogs()
    rows = []
    for candidate in registry["candidates"]:
        catalog_name = "arch-search-v2" if candidate["candidate_id"].startswith("V2-") else "arch-search-v1"
        catalog = catalogs[catalog_name]
        item = next((row for row in catalog if row["candidate_id"] == candidate["candidate_id"]), None)
        if item is None:
            raise ValueError(f"registry candidate missing from {catalog_name}: {candidate['candidate_id']}")
        started = time.perf_counter()
        model = instantiate_candidate(item).cpu().eval()
        actual_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        formula_parameters = int(item["compiled_graph"]["parameter_count"])
        input_ids = torch.arange(smoke_length, dtype=torch.long).remainder(256).unsqueeze(0)
        with torch.no_grad():
            output = model(input_ids)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        expected_shape = (1, smoke_length, 256)
        shape_ok = tuple(output.shape) == expected_shape
        rows.append({
            "rank": candidate["rank"],
            "candidate_id": candidate["candidate_id"],
            "family": candidate["family"],
            "catalog": catalog_name,
            "compiled_width": item["compiled_graph"]["width"],
            "compiled_depth": item["compiled_graph"]["depth"],
            "context_length": item["compiled_graph"]["context_length"],
            "formula_parameters": formula_parameters,
            "actual_trainable_parameters": actual_parameters,
            "parameter_delta": actual_parameters - formula_parameters,
            "parameter_delta_pct": round(100.0 * (actual_parameters - formula_parameters) / max(1, formula_parameters), 4),
            "runtime_memory_slots": item["compiled_graph"]["runtime_state"].get("external_memory_slots", 0),
            "forward_shape": list(output.shape),
            "forward_shape_ok": shape_ok,
            "forward_smoke_ms": round(elapsed_ms, 3),
            "status": "PASS" if shape_ok else "FAIL",
        })
        del model, output
    summary = {
        "schema_version": "top30-implementation-census-v1",
        "status": "PASS" if len(rows) == 30 and all(row["forward_shape_ok"] for row in rows) else "FAIL",
        "candidate_count": len(rows),
        "instantiated_count": len(rows),
        "forward_smoke_pass_count": sum(row["forward_shape_ok"] for row in rows),
        "parameter_formula_exact_count": sum(row["parameter_delta"] == 0 for row in rows),
        "parameter_formula_mismatch_count": sum(row["parameter_delta"] != 0 for row in rows),
        "parameter_formula_mismatches": [
            {key: row[key] for key in ("candidate_id", "formula_parameters", "actual_trainable_parameters", "parameter_delta", "parameter_delta_pct")}
            for row in rows if row["parameter_delta"] != 0
        ],
        "scope": "CPU forward-shape and parameter-inventory audit only; no training or capability claim",
        "registry_sha256": hashlib.sha256(json.dumps(registry, sort_keys=True).encode("utf-8")).hexdigest(),
        "candidates": rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path, default=Path("artifacts/top30/implementation-census-v1.json"))
    parser.add_argument("--smoke-length", type=int, default=16)
    args = parser.parse_args()
    registry = json.loads(args.input.read_text(encoding="utf-8"))
    result = run_census(registry, smoke_length=args.smoke_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "schema_version", "status", "candidate_count", "forward_smoke_pass_count",
        "parameter_formula_exact_count", "parameter_formula_mismatch_count",
    )}, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
