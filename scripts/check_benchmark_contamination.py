"""Disk-backed benchmark contamination screening for JSONL corpora.

Reports exact normalized matches and high n-gram overlap. It flags only; it
never removes training records. This is a screening heuristic, not proof of leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
import unicodedata
from pathlib import Path


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def shingles(text: str, size: int = 8) -> set[str]:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if cjk >= max(4, len(text) // 5):
        units = list(text.replace(" ", ""))
    else:
        units = text.split()
    if len(units) < size:
        return {" ".join(units)} if units else set()
    return {
        hashlib.sha256("\x1f".join(units[i:i + size]).encode("utf-8")).hexdigest()
        for i in range(len(units) - size + 1)
    }


def read_text(record: dict) -> str | None:
    for key in ("text", "prompt", "question"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, nargs="+", required=True)
    parser.add_argument("--benchmarks", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlap-threshold", type=float, default=0.8)
    parser.add_argument("--exact-only", action="store_true",
                        help="Index and compare normalized exact hashes only; skip shingle indexing.")
    args = parser.parse_args()
    if not 0 < args.overlap_threshold <= 1:
        raise ValueError("overlap threshold must be in (0, 1]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agi-contamination-") as temp_dir:
        db = sqlite3.connect(str(Path(temp_dir) / "fingerprints.sqlite3"))
        db.execute("CREATE TABLE fingerprints (kind TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY(kind, value))")
        corpus_docs = 0
        for path in args.corpus:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    text = read_text(record)
                    if text is None:
                        continue
                    normalized = normalize(text)
                    if not normalized:
                        continue
                    corpus_docs += 1
                    exact = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    db.execute("INSERT OR IGNORE INTO fingerprints VALUES ('exact', ?)", (exact,))
                    if not args.exact_only:
                        db.executemany(
                            "INSERT OR IGNORE INTO fingerprints VALUES ('shingle', ?)",
                            ((value,) for value in shingles(normalized)),
                        )
        db.commit()

        findings = []
        benchmark_docs = 0
        for path in args.benchmarks:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    text = read_text(record)
                    if text is None:
                        continue
                    benchmark_docs += 1
                    normalized = normalize(text)
                    exact = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                    exact_hit = db.execute(
                        "SELECT 1 FROM fingerprints WHERE kind='exact' AND value=?", (exact,)
                    ).fetchone() is not None
                    query_shingles = set() if args.exact_only else shingles(normalized)
                    hits = 0
                    if not args.exact_only:
                        values = sorted(query_shingles)
                        for offset in range(0, len(values), 400):
                            batch = values[offset:offset + 400]
                            if not batch:
                                continue
                            placeholders = ",".join("?" for _ in batch)
                            hits += db.execute(
                                f"SELECT COUNT(*) FROM fingerprints WHERE kind='shingle' AND value IN ({placeholders})",
                                batch,
                            ).fetchone()[0]
                    overlap = hits / max(len(query_shingles), 1) if query_shingles else 0.0
                    if exact_hit or (not args.exact_only and overlap >= args.overlap_threshold):
                        findings.append({
                            "benchmark_file": str(path),
                            "line": line_number,
                            "exact_match": exact_hit,
                            "shingle_overlap": round(overlap, 4),
                            "matched_shingles": hits,
                            "query_shingles": len(query_shingles),
                            "status": "flagged",
                        })
        db.close()

    report = {
        "format_version": 1,
        "method": ("normalized SHA-256 exact match only" if args.exact_only else
                   "normalized SHA-256 exact match + 8-token/character-shingle overlap"),
        "exact_only": args.exact_only,
        "overlap_threshold": args.overlap_threshold,
        "corpus_documents": corpus_docs,
        "benchmark_documents": benchmark_docs,
        "flagged_documents": len(findings),
        "findings": findings,
        "limitations": [
            "Heuristic screening only; paraphrases and semantic leakage may be missed.",
            "Common phrases can cause false positives; inspect flagged examples manually.",
            "This tool flags contamination candidates and does not delete or modify corpus records.",
        ],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "corpus_documents", "benchmark_documents", "flagged_documents"
    )}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
