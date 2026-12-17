"""Enrich PubMed JSONL records with NCBI MeSH metadata via E-utilities."""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from collections.abc import Iterable
from typing import Any

try:
    from scripts.domain_labels import classify_domain_from_metadata
except ModuleNotFoundError:
    from domain_labels import classify_domain_from_metadata

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
PMID_RE = re.compile(r"^\d{1,9}$")
PMCID_RE = re.compile(r"^(?:PMC)?\d+$", re.IGNORECASE)
MESH_TAG = "MeshHeading"


def normalize_pubmed_identifier(value: Any) -> tuple[str, str] | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if candidate.startswith(("http://", "https://")):
        path = urllib.parse.urlparse(candidate).path.rstrip("/")
        candidate = path.rsplit("/", 1)[-1]
    candidate = candidate.removeprefix("PMID:").strip()
    if candidate.upper().startswith("PMC"):
        digits = candidate[3:]
        return ("pmcid", "PMC" + digits) if PMCID_RE.fullmatch("PMC" + digits) else None
    if PMID_RE.fullmatch(candidate):
        return "pmid", candidate
    return None


def parse_pubmed_xml(payload: bytes | str) -> dict[str, dict[str, Any]]:
    root = ET.fromstring(payload)
    result: dict[str, dict[str, Any]] = {}
    for article in root.findall(".//PubmedArticle"):
        citation = article.find("./MedlineCitation")
        if citation is None:
            continue
        pmid_node = citation.find("./PMID")
        pmid = (pmid_node.text or "").strip() if pmid_node is not None else ""
        if not PMID_RE.fullmatch(pmid):
            continue
        headings = []
        for heading in citation.findall(f"./MeshHeadingList/{MESH_TAG}"):
            descriptor = heading.find("./DescriptorName")
            if descriptor is None:
                continue
            item = {
                "descriptor": (descriptor.text or "").strip(),
                "ui": descriptor.attrib.get("UI"),
                "major_topic": descriptor.attrib.get("MajorTopicYN") == "Y",
                "auto_hm": descriptor.attrib.get("AutoHM") == "Y",
                "qualifiers": [],
            }
            for qualifier in heading.findall("./QualifierName"):
                item["qualifiers"].append({
                    "name": (qualifier.text or "").strip(),
                    "ui": qualifier.attrib.get("UI"),
                    "major_topic": qualifier.attrib.get("MajorTopicYN") == "Y",
                    "auto_hm": qualifier.attrib.get("AutoHM") == "Y",
                })
            headings.append(item)
        result[pmid] = {
            "pmid": pmid,
            "mesh_headings": headings,
            "mesh_descriptors": sorted({h["descriptor"] for h in headings if h["descriptor"]}),
        }
    return result


class PubMedMetadataClient:
    def __init__(
        self,
        cache_path: Path,
        *,
        email: str,
        tool: str = "AGIFoundatioCorpusMetadata",
        api_key: str | None = None,
        min_interval: float | None = None,
        timeout: float = 60.0,
        retries: int = 5,
        opener: Any = urllib.request.urlopen,
        sleep: Any = time.sleep,
    ) -> None:
        self.cache_path = cache_path
        self.email = email
        self.tool = tool
        self.api_key = api_key or os.environ.get("NCBI_API_KEY")
        self.min_interval = min_interval if min_interval is not None else (0.12 if self.api_key else 0.34)
        self.timeout = timeout
        self.retries = retries
        self.opener = opener
        self.sleep = sleep
        self.last_request = 0.0
        self.cache: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self.cache = loaded

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        temp.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.cache_path)

    def _request(self, url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": f"{self.tool}/1.0 ({self.email})"})
        for attempt in range(self.retries + 1):
            elapsed = time.monotonic() - self.last_request
            if self.last_request and elapsed < self.min_interval:
                self.sleep(self.min_interval - elapsed)
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    payload = response.read()
                self.last_request = time.monotonic()
                return payload
            except urllib.error.HTTPError as error:
                self.last_request = time.monotonic()
                if error.code not in (429, 500, 502, 503, 504) or attempt >= self.retries:
                    raise
                self.sleep(min(60.0, 2.0 * (2 ** attempt)))
            except (urllib.error.URLError, TimeoutError):
                self.last_request = time.monotonic()
                if attempt >= self.retries:
                    raise
                self.sleep(min(60.0, 2.0 * (2 ** attempt)))
        raise RuntimeError("NCBI request failed without a response")

    def _params(self) -> dict[str, str]:
        params = {"tool": self.tool, "email": self.email}
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _resolve_pmcids(self, pmcids: list[str]) -> dict[str, str]:
        if not pmcids:
            return {}
        params = self._params()
        params.update({"ids": ",".join(pmcids), "format": "json"})
        payload = self._request(IDCONV + "?" + urllib.parse.urlencode(params))
        data = json.loads(payload)
        return {
            row["pmcid"]: str(row["pmid"])
            for row in data.get("records", [])
            if row.get("pmcid") and row.get("pmid") and PMID_RE.fullmatch(str(row["pmid"]))
        }

    def fetch(self, identifiers: Iterable[tuple[str, str]]) -> dict[str, dict[str, Any]]:
        unique = sorted(set(identifiers))
        pmcids = [value for kind, value in unique if kind == "pmcid"]
        pmid_to_pmcid = self._resolve_pmcids([x for x in pmcids if "pmcid:" + x not in self.cache])
        for pmcid, pmid in pmid_to_pmcid.items():
            self.cache["pmcid:" + pmcid] = {"pmid": pmid}
        pmids = {value for kind, value in unique if kind == "pmid"}
        pmids.update(pmid_to_pmcid.values())
        for pmcid in pmcids:
            cached_mapping = self.cache.get("pmcid:" + pmcid, {})
            if cached_mapping.get("pmid"):
                pmids.add(str(cached_mapping["pmid"]))
        missing = sorted(pmid for pmid in pmids if "pmid:" + pmid not in self.cache)
        for offset in range(0, len(missing), 200):
            batch = missing[offset:offset + 200]
            params = self._params()
            params.update({"db": "pubmed", "id": ",".join(batch), "retmode": "xml"})
            payload = self._request(EUTILS + "/efetch.fcgi?" + urllib.parse.urlencode(params))
            parsed = parse_pubmed_xml(payload)
            for pmid in batch:
                if pmid in parsed:
                    self.cache["pmid:" + pmid] = parsed[pmid]
            self._save()
        for pmcid, pmid in pmid_to_pmcid.items():
            self.cache["pmcid:" + pmcid] = {"pmid": pmid}
        self._save()
        output = {}
        for kind, value in unique:
            key = kind + ":" + value
            if kind == "pmcid":
                pmid = self.cache.get(key, {}).get("pmid")
                if pmid:
                    metadata = self.cache.get("pmid:" + str(pmid))
                    if metadata:
                        output[key] = {**metadata, "pmcid": value}
            elif key in self.cache:
                output[key] = self.cache[key]
        return output


def enrich_jsonl(input_path: Path, output_path: Path, cache_path: Path, *, email: str, api_key: str | None = None) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    rows: list[dict[str, Any]] = []
    identifiers: list[tuple[str, str]] = []
    missing_ids = 0
    with input_path.open("r", encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{input_path}:{line_no}: expected JSON object")
            raw = row.get("document_id") or row.get("id") or row.get("pmid") or row.get("pmcid") or row.get("url")
            identifier = normalize_pubmed_identifier(str(raw or ""))
            if identifier:
                row["_pubmed_identifier"] = identifier
                identifiers.append(identifier)
            else:
                missing_ids += 1
            rows.append(row)

    client = PubMedMetadataClient(cache_path, email=email, api_key=api_key)
    metadata = client.fetch(identifiers)
    enriched = 0
    with output_path.open("w", encoding="utf-8") as output:
        for row in rows:
            identifier = row.pop("_pubmed_identifier", None)
            item = metadata.get(identifier[0] + ":" + identifier[1]) if identifier else None
            if item:
                row["pubmed_metadata"] = item
                provenance = {
                    "provider": "NCBI PubMed E-utilities",
                    "retrieved_at": datetime.now(UTC).isoformat(),
                    "pmid": item.get("pmid"),
                    "pmcid": item.get("pmcid"),
                    "mapping_version": "pubmed-mesh-map-v1",
                }
                row["pubmed_metadata_provenance"] = provenance
                label = classify_domain_from_metadata({"mesh_terms": item.get("mesh_descriptors", [])})
                if label:
                    row.update(label)
                    row["domain_label_provenance"] = provenance
                enriched += 1
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "manifest_version": "agi-pubmed-mesh-enrichment-v1",
        "input_path": input_path.name,
        "output_path": output_path.name,
        "cache_path": cache_path.name,
        "input_records": len(rows),
        "records_with_pubmed_id": len(identifiers),
        "records_without_pubmed_id": missing_ids,
        "unique_identifiers": len(set(identifiers)),
        "records_enriched": enriched,
        "records_not_found": len(set(identifiers)) - len(metadata),
        "provider": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        "retrieved_at": datetime.now(UTC).isoformat(),
        "request_policy": {
            "serial_connections": 1,
            "minimum_interval_seconds": client.min_interval,
            "max_pmids_per_request": 200,
            "api_key_configured": bool(client.api_key),
        },
        "mapping_version": "pubmed-mesh-map-v1",
    }
    output_path.with_suffix(output_path.suffix + ".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--email", default=os.environ.get("NCBI_EMAIL"), required=os.environ.get("NCBI_EMAIL") is None)
    parser.add_argument("--api-key", default=os.environ.get("NCBI_API_KEY"))
    args = parser.parse_args()
    print(json.dumps(enrich_jsonl(args.input, args.output, args.cache, email=args.email, api_key=args.api_key), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
