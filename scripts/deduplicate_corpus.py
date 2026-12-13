"""Deterministic cross-shard exact and near-duplicate filtering for JSONL corpora.

Uses SQLite for persistent exact-hash and MinHash-LSH indexes. Input files are
processed in sorted path order; the first occurrence is retained as the
representative. The tool preserves source JSON records and writes a JSONL
manifest describing every rejected duplicate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+", re.IGNORECASE)
DEFAULT_HASHES = 64
DEFAULT_BANDS = 8


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def shingles(text: str, width: int = 5) -> set[str]:
    units: list[str] = []
    for token in TOKEN_RE.findall(normalize(text)):
        if re.fullmatch(r"[\u3400-\u4dbf\u4e00-\u9fff]+", token):
            units.extend(token[i : i + 2] for i in range(max(1, len(token) - 1)))
        else:
            units.append(token)
    if not units:
        return set()
    if len(units) < width:
        return {"\x1f".join(units)}
    return {"\x1f".join(units[i : i + width]) for i in range(len(units) - width + 1)}


def digest(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def hash64(value: str, seed: int) -> int:
    payload = seed.to_bytes(4, "big") + value.encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def signature(tokens: set[str], count: int = DEFAULT_HASHES) -> tuple[int, ...]:
    if not tokens:
        return tuple([0] * count)
    return tuple(min(hash64(token, seed) for token in tokens) for seed in range(count))


def band_keys(sig: tuple[int, ...], bands: int = DEFAULT_BANDS) -> list[str]:
    if len(sig) % bands:
        raise ValueError("signature length must be divisible by band count")
    rows = len(sig) // bands
    return [
        hashlib.sha256(",".join(map(str, sig[i * rows : (i + 1) * rows])).encode()).hexdigest()
        for i in range(bands)
    ]


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def iter_rows(paths: Iterable[Path]):
    for path in sorted(paths, key=lambda item: item.as_posix()):
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValueError(f"{path}:{line_no}: expected object with string text")
                yield path, line_no, row


def deduplicate(inputs: list[Path], output: Path, report: Path, db_path: Path,
                threshold: float = 0.88, hashes: int = DEFAULT_HASHES,
                bands: int = DEFAULT_BANDS) -> dict:
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    if hashes % bands:
        raise ValueError("hashes must be divisible by bands")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("CREATE TABLE IF NOT EXISTS exact (key TEXT PRIMARY KEY, row_id INTEGER)")
    connection.execute("CREATE TABLE IF NOT EXISTS docs (row_id INTEGER PRIMARY KEY, shingles TEXT, source TEXT, line_no INTEGER)")
    connection.execute("CREATE TABLE IF NOT EXISTS buckets (band_key TEXT, row_id INTEGER, PRIMARY KEY (band_key,row_id))")
    connection.execute("CREATE INDEX IF NOT EXISTS buckets_key ON buckets(band_key)")
    connection.execute("DELETE FROM exact")
    connection.execute("DELETE FROM docs")
    connection.execute("DELETE FROM buckets")

    stats = {"input_documents": 0, "kept_documents": 0, "exact_duplicates": 0,
             "near_duplicates": 0, "invalid_empty_documents": 0,
             "threshold": threshold, "minhash_hashes": hashes, "bands": bands,
             "representative_policy": "first record in lexicographically sorted input order"}
    with output.open("w", encoding="utf-8") as kept, report.open("w", encoding="utf-8") as rejected:
        for source, line_no, row in iter_rows(inputs):
            stats["input_documents"] += 1
            text = row["text"]
            normalized = normalize(text)
            if not normalized:
                stats["invalid_empty_documents"] += 1
                rejected.write(json.dumps({"source": str(source), "line": line_no,
                                           "reason": "empty_after_normalization"}, ensure_ascii=False) + "\n")
                continue
            exact_key = digest(text)
            exact_hit = connection.execute("SELECT row_id FROM exact WHERE key=?", (exact_key,)).fetchone()
            if exact_hit:
                stats["exact_duplicates"] += 1
                rejected.write(json.dumps({"source": str(source), "line": line_no,
                                           "reason": "exact_duplicate", "representative_row_id": exact_hit[0],
                                           "content_sha256": exact_key}, ensure_ascii=False) + "\n")
                continue

            token_set = shingles(text)
            sig = signature(token_set, hashes)
            keys = band_keys(sig, bands)
            candidates: set[int] = set()
            for key in keys:
                candidates.update(item[0] for item in connection.execute(
                    "SELECT row_id FROM buckets WHERE band_key=?", (key,)))
            best_id, best_score = None, 0.0
            for candidate_id in sorted(candidates):
                packed = connection.execute("SELECT shingles FROM docs WHERE row_id=?", (candidate_id,)).fetchone()
                other = set(packed[0].split("\x1e")) if packed and packed[0] else set()
                score = jaccard(token_set, other)
                if score > best_score:
                    best_id, best_score = candidate_id, score
            if best_id is not None and best_score >= threshold:
                stats["near_duplicates"] += 1
                rejected.write(json.dumps({"source": str(source), "line": line_no,
                                           "reason": "near_duplicate", "representative_row_id": best_id,
                                           "estimated_exact_jaccard": round(best_score, 6),
                                           "content_sha256": exact_key}, ensure_ascii=False) + "\n")
                continue

            row_id = stats["kept_documents"] + 1
            kept.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            connection.execute("INSERT INTO exact(key,row_id) VALUES (?,?)", (exact_key, row_id))
            connection.execute("INSERT INTO docs(row_id,shingles,source,line_no) VALUES (?,?,?,?)",
                               (row_id, "\x1e".join(sorted(token_set)), str(source), line_no))
            connection.executemany("INSERT INTO buckets(band_key,row_id) VALUES (?,?)",
                                   [(key, row_id) for key in keys])
            stats["kept_documents"] += 1
            if stats["input_documents"] % 1000 == 0:
                connection.commit()
        connection.commit()
    connection.close()
    stats["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    stats["rejection_report_sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
    report.with_suffix(report.suffix + ".summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.88)
    parser.add_argument("--hashes", type=int, default=DEFAULT_HASHES)
    parser.add_argument("--bands", type=int, default=DEFAULT_BANDS)
    args = parser.parse_args()
    print(json.dumps(deduplicate(args.input, args.output, args.report, args.db,
                                 args.threshold, args.hashes, args.bands),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
