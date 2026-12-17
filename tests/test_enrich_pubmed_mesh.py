from __future__ import annotations

import json
from pathlib import Path

from scripts.enrich_pubmed_mesh import (
    PubMedMetadataClient,
    enrich_jsonl,
    normalize_pubmed_identifier,
    parse_pubmed_xml,
)


def test_normalize_pmid_pmcid_and_url() -> None:
    assert normalize_pubmed_identifier("12345678") == ("pmid", "12345678")
    assert normalize_pubmed_identifier("PMC176545") == ("pmcid", "PMC176545")
    assert normalize_pubmed_identifier("https://pmc.ncbi.nlm.nih.gov/articles/PMC176545/") == ("pmcid", "PMC176545")
    assert normalize_pubmed_identifier("PMID:12345678") == ("pmid", "12345678")
    assert normalize_pubmed_identifier("not-an-id") is None


def test_parse_mesh_descriptors_qualifiers_and_auto_hm() -> None:
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>12345678</PMID>
      <MeshHeadingList>
        <MeshHeading><DescriptorName UI="D000001" MajorTopicYN="Y">Calcimycin</DescriptorName>
          <QualifierName UI="Q000001" MajorTopicYN="N">pharmacology</QualifierName></MeshHeading>
        <MeshHeading><DescriptorName UI="D000002" AutoHM="Y">Animals</DescriptorName></MeshHeading>
      </MeshHeadingList>
    </MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    result = parse_pubmed_xml(xml)["12345678"]
    assert result["mesh_descriptors"] == ["Animals", "Calcimycin"]
    assert result["mesh_headings"][0]["major_topic"] is True
    assert result["mesh_headings"][1]["auto_hm"] is True
    assert result["mesh_headings"][0]["qualifiers"][0]["name"] == "pharmacology"


def test_client_uses_cached_pmid_without_network(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({
        "pmid:12345678": {"pmid": "12345678", "mesh_descriptors": ["Medicine"], "mesh_headings": []}
    }), encoding="utf-8")
    client = PubMedMetadataClient(
        cache, email="test@example.org",
        opener=lambda *a, **k: (_ for _ in ()).throw(AssertionError("network called")),
    )
    assert "pmid:12345678" in client.fetch([("pmid", "12345678")])


def test_enrichment_emits_mesh_label_and_provenance(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"document_id": "12345678", "text": "abstract"}) + "\n", encoding="utf-8")
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({
        "pmid:12345678": {
            "pmid": "12345678",
            "mesh_descriptors": ["Medicine"],
            "mesh_headings": [],
        }
    }), encoding="utf-8")
    output = tmp_path / "enriched.jsonl"
    manifest = enrich_jsonl(source, output, cache, email="test@example.org")
    row = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["records_enriched"] == 1
    assert row["domain_label"] == "science_technology"
    assert row["domain_label_provenance"]["provider"] == "NCBI PubMed E-utilities"


def test_cached_pmcid_mapping_reuses_cached_pmid_metadata(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({
        "pmcid:PMC176545": {"pmid": "12345678"},
        "pmid:12345678": {
            "pmid": "12345678",
            "mesh_descriptors": ["Medicine"],
            "mesh_headings": [],
        },
    }), encoding="utf-8")
    client = PubMedMetadataClient(
        cache,
        email="test@example.org",
        opener=lambda *a, **k: (_ for _ in ()).throw(AssertionError("network called")),
    )
    result = client.fetch([("pmcid", "PMC176545")])
    assert result["pmcid:PMC176545"]["pmid"] == "12345678"
    assert result["pmcid:PMC176545"]["mesh_descriptors"] == ["Medicine"]
