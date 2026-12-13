#!/usr/bin/env python3
"""Create a deterministic acquisition plan for HPLT v3 language-specific WDS shards.

This planner only reads the public map and emits selected shard URLs. It does not
download corpus contents or mark underlying webpage text as rights-cleared.
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from urllib.parse import urlsplit

HPLT_BASE_URL = "https://data.hplt-project.org/three/sorted"
HPLT_DATASET_REVISION = "3394d6ba8dae4da834e3b11771daf95028a960b1"
HPLT_CARD_URL = "https://huggingface.co/datasets/HPLT/HPLT3.0"
HPLT_LICENSE_NOTE = (
    "CC0 applies to packaging only; HPLT does not own extracted webpage text. "
    "Underlying source rights remain pending review."
)


def parse_hplt_map(map_text: str, language: str) -> list[dict]:
    """Parse and validate a language map into stable WDS-sorted shard records."""
    if not re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", language):
        raise ValueError(f"invalid HPLT language-script code: {language!r}")
    expected_prefix = f"/three/sorted/{language}/"
    shard_pattern = re.compile(r"^(?P<wds>10|[5-9])_(?P<part>[1-9][0-9]*)\\.jsonl\\.zst$")
    records = []
    seen = set()
    for raw_line in map_text.splitlines():
        url = raw_line.strip()
        if not url:
            continue
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "data.hplt-project.org":
            raise ValueError(f"unexpected HPLT shard host or scheme: {url!r}")
        if parsed.query or parsed.fragment or not parsed.path.startswith(expected_prefix):
            raise ValueError(f"shard URL does not match language {language}: {url!r}")
        filename = parsed.path[len(expected_prefix):]
        if "/" in filename:
            raise ValueError(f"unexpected nested shard path: {url!r}")
        match = shard_pattern.fullmatch(filename)
        if not match:
            raise ValueError(f"unrecognized HPLT shard filename: {filename!r}")
        if url in seen:
            raise ValueError(f"duplicate shard URL in map: {url}")
        seen.add(url)
        records.append({
            "language": language,
            "wds_bin": int(match.group("wds")),
            "part": int(match.group("part")),
            "url": url,
        })
    if not records:
        raise ValueError("HPLT map contains no valid shard URLs")
    return sorted(records, key=lambda item: (-item["wds_bin"], item["part"], item["url"]))


def select_hplt_shards(
    shards: list[dict],
    *,
    min_wds: int,
    max_wds: int,
    max_shards: int | None = None,
) -> list[dict]:
    """Select a deterministic WDS interval, with an optional shard cap."""
    if not 5 <= min_wds <= 10 or not 5 <= max_wds <= 10:
        raise ValueError("WDS bounds must be between 5 and 10")
    if min_wds > max_wds:
        raise ValueError("min_wds must be less than or equal to max_wds")
    if max_shards is not None and max_shards <= 0:
        raise ValueError("max_shards must be positive")
    selected = [item for item in shards if min_wds <= item["wds_bin"] <= max_wds]
    selected = sorted(selected, key=lambda item: (-item["wds_bin"], item["part"], item["url"]))
    return selected[:max_shards] if max_shards is not None else selected


def build_hplt_plan(
    map_text: str,
    *,
    language: str,
    map_url: str,
    min_wds: int,
    max_wds: int,
    max_shards: int | None,
) -> dict:
    all_shards = parse_hplt_map(map_text, language)
    selected = select_hplt_shards(
        all_shards, min_wds=min_wds, max_wds=max_wds, max_shards=max_shards
    )
    available_counts = Counter(str(item["wds_bin"]) for item in all_shards)
    selected_counts = Counter(str(item["wds_bin"]) for item in selected)
    return {
        "schema_version": 1,
        "dataset_id": "HPLT/HPLT3.0",
        "dataset_revision": HPLT_DATASET_REVISION,
        "dataset_card_url": HPLT_CARD_URL,
        "source_id": "HPLT/HPLT3.0",
        "language": language,
        "map_url": map_url,
        "checksums_url": f"{HPLT_BASE_URL}/{language}.md5",
        "manifest_url": f"{HPLT_BASE_URL}/manifest.json",
        "selection": {"min_wds": min_wds, "max_wds": max_wds, "max_shards": max_shards},
        "available_shards": len(all_shards),
        "available_shards_by_wds": dict(sorted(available_counts.items(), key=lambda pair: int(pair[0]))),
        "selected_shards": len(selected),
        "selected_shards_by_wds": dict(sorted(selected_counts.items(), key=lambda pair: int(pair[0]))),
        "rights": {
            "declared_packaging_license": "CC0-1.0",
            "license_review_status": "pending",
            "note": HPLT_LICENSE_NOTE,
        },
        "shards": selected,
        "acquisition_status": "plan_only_not_downloaded",
        "token_count_status": "must_recount_with_project_sentencepiece_tokenizer",
    }


def read_map(map_url: str, map_file: Path | None) -> str:
    if map_file is not None:
        return map_file.read_text(encoding="utf-8")
    try:
        with urlopen(map_url, timeout=60) as response:
            payload = response.read()
    except (OSError, URLError) as exc:
        raise RuntimeError(f"unable to fetch HPLT map {map_url}: {exc}") from exc
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("HPLT map is not valid UTF-8") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", default="cmn_Hans")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--map-url", default=None)
    source.add_argument("--map-file", type=Path)
    parser.add_argument("--min-wds", type=int, default=10)
    parser.add_argument("--max-wds", type=int, default=10)
    parser.add_argument("--max-shards", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    map_url = args.map_url or f"{HPLT_BASE_URL}/{args.language}.map"
    try:
        map_text = read_map(map_url, args.map_file)
        plan = build_hplt_plan(
            map_text, language=args.language, map_url=map_url,
            min_wds=args.min_wds, max_wds=args.max_wds, max_shards=args.max_shards,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "language": args.language,
        "available_shards": plan["available_shards"],
        "selected_shards": plan["selected_shards"],
        "selected_shards_by_wds": plan["selected_shards_by_wds"],
        "acquisition_status": plan["acquisition_status"],
        "license_review_status": plan["rights"]["license_review_status"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
