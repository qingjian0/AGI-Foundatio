"""Disk-backed exact and document-level benchmark contamination screening.

Near matches are measured within one corpus document, not across a corpus-wide
union of shingles. The scanner flags candidates only; it never edits the corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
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
                        help="Compare normalized exact hashes only; skip shingle indexing.")
    args = parser.parse_args()
    if not 0 < args.overlap_threshold <= 1:
        raise ValueError("overlap threshold must be in (0, 1]")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # The benchmark side is small: build an inverted index from each shingle
    # to benchmark rows. Corpus shingles are compared document by document.
    benchmark_rows: list[dict] = []
    exact_to_benchmarks: dict[str, list[int]] = defaultdict(list)
    shingle_to_benchmarks: dict[str, list[int]] = defaultdict(list)
    for path in args.benchmarks:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                text = read_text(record)
                if text is None:
                    continue
                normalized = normalize(text)
                if not normalized:
                    continue
                exact = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
                query_shingles = set() if args.exact_only else shingles(normalized)
                row = {
                    "benchmark_file": str(path),
                    "line": line_number,
                    "exact_hash": exact,
                    "query_shingles": query_shingles,
                    "exact_match": False,
                    "max_shingle_overlap": 0.0,
                    "matched_shingles": 0,
                    "best_corpus_file": None,
                    "best_corpus_line": None,
                }
                index = len(benchmark_rows)
                benchmark_rows.append(row)
                exact_to_benchmarks[exact].append(index)
                for value in query_shingles:
                    shingle_to_benchmarks[value].append(index)

    corpus_docs = 0
    for path in args.corpus:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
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
                for index in exact_to_benchmarks.get(exact, ()):
                    row = benchmark_rows[index]
                    row["exact_match"] = True
                    row["max_shingle_overlap"] = 1.0
                    row["matched_shingles"] = len(row["query_shingles"])
                    row["best_corpus_file"] = str(path)
                    row["best_corpus_line"] = line_number

                if args.exact_only:
                    continue

                # Count each shared shingle once per corpus document. This
                # prevents matches scattered across unrelated documents from
                # being aggregated into a false near-duplicate hit.
                shared_counts: dict[int, int] = defaultdict(int)
                seen_shared: set[str] = set()
                for value in shingles(normalized):
                    candidate_ids = shingle_to_benchmarks.get(value)
                    if not candidate_ids or value in seen_shared:
                        continue
                    seen_shared.add(value)
                    for index in candidate_ids:
                        shared_counts[index] += 1
                for index, hits in shared_counts.items():
                    row = benchmark_rows[index]
                    denominator = max(len(row["query_shingles"]), 1)
                    overlap = hits / denominator
                    if overlap > row["max_shingle_overlap"]:
                        row["max_shingle_overlap"] = overlap
                        row["matched_shingles"] = hits
                        row["best_corpus_file"] = str(path)
                        row["best_corpus_line"] = line_number

    findings = []
    for row in benchmark_rows:
        overlap = row["max_shingle_overlap"]
        if row["exact_match"] or (
            not args.exact_only and overlap >= args.overlap_threshold
        ):
            findings.append({
                "benchmark_file": row["benchmark_file"],
                "line": row["line"],
                "exact_match": row["exact_match"],
                "shingle_overlap": round(overlap, 4),
                "matched_shingles": row["matched_shingles"],
                "query_shingles": len(row["query_shingles"]),
                "best_corpus_file": row["best_corpus_file"],
                "best_corpus_line": row["best_corpus_line"],
                "status": "flagged",
            })

    report = {
        "format_version": 2,
        "method": ("normalized SHA-256 exact match only" if args.exact_only else
                   "normalized SHA-256 exact match + per-document 8-token/character-shingle containment"),
        "overlap_threshold": args.overlap_threshold,
        "corpus_documents": corpus_docs,
        "benchmark_documents": len(benchmark_rows),
        "flagged_documents": len(findings),
        "findings": findings,
        "limitations": [
            "Heuristic screening only; paraphrases and semantic leakage may be missed.",
            "Common phrases can cause false positives; inspect flagged examples manually.",
            "Near-overlap is measured against one corpus document using query-shingle containment.",
            "Queries shorter than eight tokens/characters use one whole-query shingle; embedded partial matches may be missed.",
            "This tool flags contamination candidates and does not delete or modify corpus records.",
        ],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "corpus_documents": corpus_docs,
        "benchmark_documents": len(benchmark_rows),
        "flagged_documents": len(findings),
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
