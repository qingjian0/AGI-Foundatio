from __future__ import annotations

import json
from pathlib import Path

from scripts.enrich_arxiv_categories import (
    ArxivMetadataClient,
    normalize_arxiv_id,
    parse_atom_feed,
    enrich_jsonl,
)


def test_normalize_modern_legacy_and_url_ids() -> None:
    assert normalize_arxiv_id("2301.01234v2") == "2301.01234"
    assert normalize_arxiv_id("https://arxiv.org/abs/2301.01234v3") == "2301.01234"
    assert normalize_arxiv_id("hep-th/9901001v1") == "hep-th/9901001"
    assert normalize_arxiv_id("not-an-arxiv-id") is None


def test_parse_primary_and_secondary_categories() -> None:
    xml = """<?xml version="1.0"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2301.01234v2</id>
        <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
        <category term="stat.ML" scheme="http://arxiv.org/schemas/atom"/>
        <arxiv:primary_category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
      </entry>
    </feed>"""
    result = parse_atom_feed(xml)
    assert result["2301.01234"]["primary_category"] == "cs.LG"
    assert result["2301.01234"]["categories"] == ["cs.LG", "stat.ML"]


def test_parse_missing_primary_category_keeps_secondary_categories() -> None:
    xml = """<feed xmlns="http://www.w3.org/2005/Atom">
      <entry><id>http://arxiv.org/abs/2301.00001</id>
      <category term="math.NT" scheme="http://arxiv.org/schemas/atom"/></entry>
    </feed>"""
    result = parse_atom_feed(xml)
    assert result["2301.00001"]["primary_category"] is None
    assert result["2301.00001"]["categories"] == ["math.NT"]


def test_client_cache_hit_avoids_network(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"2301.01234": {"arxiv_id": "2301.01234"}}), encoding="utf-8")
    client = ArxivMetadataClient(cache, opener=lambda *a, **k: (_ for _ in ()).throw(AssertionError("network called")))
    assert client.fetch(["2301.01234"]) == {"2301.01234": {"arxiv_id": "2301.01234"}}


def test_enrichment_writes_domain_label_and_provenance(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps({"document_id": "2301.01234", "text": "Abstract"}) + "\\n",
        encoding="utf-8",
    )
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps({
            "2301.01234": {
                "arxiv_id": "2301.01234",
                "primary_category": "math.NT",
                "categories": ["math.NT"],
                "metadata_url": "https://export.arxiv.org/api/query?id_list=2301.01234",
            }
        }),
        encoding="utf-8",
    )
    output = tmp_path / "enriched.jsonl"
    manifest = enrich_jsonl(source, output, cache)
    row = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["records_enriched"] == 1
    assert row["domain_label"] == "math_logic"
    assert row["domain_label_method"] == "explicit_taxonomy_metadata_v1"
    assert row["domain_label_provenance"]["provider"] == "arXiv Atom API"
