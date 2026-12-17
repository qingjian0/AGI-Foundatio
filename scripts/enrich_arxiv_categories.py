"""Enrich arXiv JSONL records with authoritative primary-category metadata.

The client is deliberately serial and rate-limited (one request per 3 seconds).
It uses only arXiv descriptive metadata; it does not fetch paper full text.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from collections.abc import Iterable
from pathlib import Path
from typing import Any

try:
    from scripts.domain_labels import classify_domain_from_metadata
except ModuleNotFoundError:
    from domain_labels import classify_domain_from_metadata

ATOM = "http://www.w3.org/2005/Atom"
ARXIV = "http://arxiv.org/schemas/atom"
API_URL = "https://export.arxiv.org/api/query"
ID_RE = re.compile(r"(?<![A-Za-z0-9])((?:[a-z][a-z.-]+/)?(?:\d{4}\.\d{4,5}|\d{7}))(?:v\d+)?", re.IGNORECASE)


def normalize_arxiv_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if candidate.startswith(("http://", "https://")):
        candidate = urllib.parse.urlparse(candidate).path
        candidate = candidate.removeprefix("/abs/").removeprefix("/pdf/")
    candidate = candidate.removesuffix(".pdf")
    match = ID_RE.search(candidate)
    return match.group(1) if match else None


def parse_atom_feed(payload: bytes | str) -> dict[str, dict[str, Any]]:
    root = ET.fromstring(payload)
    records: dict[str, dict[str, Any]] = {}
    for entry in root.findall(f"{{{ATOM}}}entry"):
        id_node = entry.find(f"{{{ATOM}}}id")
        arxiv_id = normalize_arxiv_id(id_node.text if id_node is not None else None)
        if not arxiv_id:
            continue
        primary_node = entry.find(f"{{{ARXIV}}}primary_category")
        primary = primary_node.attrib.get("term") if primary_node is not None else None
        categories = sorted({
            node.attrib["term"]
            for node in entry.findall(f"{{{ATOM}}}category")
            if node.attrib.get("scheme") == ARXIV and node.attrib.get("term")
        })
        if primary and primary not in categories:
            categories.append(primary)
            categories.sort()
        records[arxiv_id] = {
            "arxiv_id": arxiv_id,
            "primary_category": primary,
            "categories": categories,
            "metadata_url": f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}",
        }
    return records


class ArxivMetadataClient:
    def __init__(
        self,
        cache_path: Path,
        *,
        min_interval: float = 3.0,
        timeout: float = 60.0,
        retries: int = 5,
        opener: Any = urllib.request.urlopen,
        sleep: Any = time.sleep,
    ) -> None:
        self.cache_path = cache_path
        self.min_interval = min_interval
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

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.cache_path)

    def fetch(self, arxiv_ids: Iterable[str], *, batch_size: int = 50) -> dict[str, dict[str, Any]]:
        if batch_size < 1 or batch_size > 50:
            raise ValueError("batch_size must be between 1 and 50")
        unique = sorted(set(arxiv_ids))
        missing = [item for item in unique if item not in self.cache]
        for offset in range(0, len(missing), batch_size):
            batch = missing[offset:offset + batch_size]
            params = urllib.parse.urlencode({"id_list": ",".join(batch), "max_results": len(batch)})
            request = urllib.request.Request(
                f"{API_URL}?{params}",
                headers={"User-Agent": "AGI-Foundatio-CorpusMetadata/1.0 (metadata enrichment)"},
            )
            payload = None
            for attempt in range(self.retries + 1):
                elapsed = time.monotonic() - self.last_request
                if self.last_request and elapsed < self.min_interval:
                    self.sleep(self.min_interval - elapsed)
                try:
                    with self.opener(request, timeout=self.timeout) as response:
                        payload = response.read()
                    self.last_request = time.monotonic()
                    break
                except urllib.error.HTTPError as error:
                    self.last_request = time.monotonic()
                    if error.code not in (429, 500, 502, 503, 504) or attempt >= self.retries:
                        raise
                    self.sleep(min(60.0, 3.0 * (2 ** attempt)))
                except (urllib.error.URLError, TimeoutError):
                    self.last_request = time.monotonic()
                    if attempt >= self.retries:
                        raise
                    self.sleep(min(60.0, 3.0 * (2 ** attempt)))
            if payload is None:
                raise RuntimeError("arXiv metadata request returned no payload")
            self.cache.update(parse_atom_feed(payload))
            self._save_cache()
        return {item: self.cache[item] for item in unique if item in self.cache}


def enrich_jsonl(input_path: Path, output_path: Path, cache_path: Path, *, batch_size: int = 50) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if batch_size < 1 or batch_size > 50:
        raise ValueError("batch_size must be between 1 and 50")

    rows: list[dict[str, Any]] = []
    ids: list[str] = []
    missing_ids = 0
    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{input_path}:{line_no}: expected JSON object")
            arxiv_id = normalize_arxiv_id(str(row.get("document_id") or row.get("id") or row.get("url") or ""))
            if not arxiv_id:
                missing_ids += 1
            else:
                row["_normalized_arxiv_id"] = arxiv_id
                ids.append(arxiv_id)
            rows.append(row)

    client = ArxivMetadataClient(cache_path)
    metadata = client.fetch(ids, batch_size=batch_size)
    enriched = 0
    with output_path.open("w", encoding="utf-8") as output:
        for row in rows:
            arxiv_id = row.pop("_normalized_arxiv_id", None)
            item = metadata.get(arxiv_id) if arxiv_id else None
            if item:
                row["arxiv_metadata"] = item
                provenance = {
                    "provider": "arXiv Atom API",
                    "retrieved_at": datetime.now(UTC).isoformat(),
                    "api_url": item["metadata_url"],
                    "mapping_version": "arxiv-category-map-v1",
                }
                row["arxiv_metadata_provenance"] = provenance
                label = classify_domain_from_metadata({
                    "primary_category": item.get("primary_category"),
                    "categories": item.get("categories", []),
                })
                if label:
                    row.update(label)
                    row["domain_label_provenance"] = provenance
                enriched += 1
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "manifest_version": "agi-arxiv-category-enrichment-v1",
        "input_path": input_path.name,
        "output_path": output_path.name,
        "cache_path": cache_path.name,
        "input_records": len(rows),
        "records_with_arxiv_id": len(ids),
        "records_without_arxiv_id": missing_ids,
        "unique_arxiv_ids": len(set(ids)),
        "records_enriched": enriched,
        "records_not_found": len(set(ids)) - len(metadata),
        "provider": "https://export.arxiv.org/api/query",
        "retrieved_at": datetime.now(UTC).isoformat(),
        "request_policy": {"serial_connections": 1, "minimum_interval_seconds": 3.0, "max_ids_per_request": 50},
        "mapping_version": "arxiv-category-map-v1",
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(enrich_jsonl(args.input, args.output, args.cache), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
