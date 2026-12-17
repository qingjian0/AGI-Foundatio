from __future__ import annotations

import json
from pathlib import Path


def test_agi_10m_registry_integrity() -> None:
    path = Path("experiments/architecture-search/agi-10m-1000-registry-v1.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows = manifest["candidates"]
    assert len(rows) == 1000
    assert len({row["candidate_id"] for row in rows}) == 1000
    signatures = {
        json.dumps([row["family"], row["factors"]], sort_keys=True, separators=(",", ":"))
        for row in rows
    }
    assert len(signatures) == 1000
    assert len({row["family"] for row in rows}) == 25
    assert sum(row["provenance_type"] == "established" for row in rows) == 600
    assert sum(row["provenance_type"] == "theoretical" for row in rows) == 200
    assert sum(row["provenance_type"] == "original" for row in rows) == 200
    assert all(row["parameter_target"] == 10_000_000 for row in rows)
