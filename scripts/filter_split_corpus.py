"""Deterministic text filtering, exact/near deduplication, quality scoring and splits.

Near deduplication uses character n-gram SimHash with LSH band indexing. It is
a surface-similarity heuristic, not semantic duplicate detection.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def assign_split(key: str, train: float, validation: float) -> str:
    value = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16) / 2**64
    if value < train:
        return "train"
    if value < train + validation:
        return "validation"
    return "test"


def simhash64(text: str, ngram_size: int = 3) -> int:
    """Stable 64-bit character n-gram SimHash using bit-sliced vote counting.

    This reduces per-feature Python vote operations from 64 to O(log(n)).
    The resulting fingerprint is exactly compatible with the previous method.
    """
    if ngram_size < 1:
        raise ValueError("ngram_size must be positive")
    compact = re.sub(r"\s+", " ", text)
    feature_count = max(1, len(compact) - ngram_size + 1)
    if len(compact) < ngram_size:
        features = (compact,)
    else:
        features = (compact[i:i + ngram_size] for i in range(feature_count))

    # Each bit position in a plane stores one bit of that lane's vote count.
    planes: list[int] = []
    for feature in features:
        fingerprint = int.from_bytes(
            hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest(), "big"
        )
        carry = fingerprint
        plane_index = 0
        while carry:
            if plane_index == len(planes):
                planes.append(0)
            next_carry = planes[plane_index] & carry
            planes[plane_index] ^= carry
            carry = next_carry
            plane_index += 1

    result = 0
    for bit in range(64):
        ones = sum(((plane >> bit) & 1) << index for index, plane in enumerate(planes))
        if ones * 2 >= feature_count:
            result |= 1 << bit
    return result
def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


class NearDuplicateIndex:
    """Deterministic LSH index with max_distance + 1 disjoint bit bands.

    By the pigeonhole principle, any pair within the configured Hamming
    distance shares at least one complete band. Wider bands reduce bucket
    collisions while preserving candidate recall for that threshold.
    """

    def __init__(self, max_distance: int = 3) -> None:
        if not 0 <= max_distance <= 7:
            raise ValueError("near-duplicate Hamming distance must be between 0 and 7")
        self.max_distance = max_distance
        self.band_count = max_distance + 1
        self.band_widths = [64 // self.band_count + (1 if i < 64 % self.band_count else 0)
                            for i in range(self.band_count)]
        self.band_offsets = []
        offset = 0
        for width in self.band_widths:
            self.band_offsets.append(offset)
            offset += width
        self.buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.fingerprints: list[int] = []

    def _band_keys(self, fingerprint: int) -> list[tuple[int, int]]:
        return [
            (band, (fingerprint >> offset) & ((1 << width) - 1))
            for band, (offset, width) in enumerate(zip(self.band_offsets, self.band_widths))
        ]

    def find_match(self, fingerprint: int) -> int | None:
        # Each bucket is append-only, so its indices are already sorted.
        # Merge the small number of candidate lists instead of allocating a
        # potentially large set and sorting it for every document.
        buckets = [self.buckets.get(key, ()) for key in self._band_keys(fingerprint)]
        previous = -1
        for index in heapq.merge(*buckets):
            if index == previous:
                continue
            previous = index
            if hamming_distance(fingerprint, self.fingerprints[index]) <= self.max_distance:
                return index
        return None

    def add(self, fingerprint: int) -> None:
        index = len(self.fingerprints)
        self.fingerprints.append(fingerprint)
        for key in self._band_keys(fingerprint):
            self.buckets[key].append(index)


def quality_score(text: str) -> dict[str, float | int]:
    """Rule-based diagnostics; score is a triage signal, not a semantic quality label."""
    length = len(text)
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text) / max(length, 1)
    alnum = sum(ch.isalnum() for ch in text) / max(length, 1)
    unique = len(set(text)) / max(length, 1)
    repeated = sum(1 for _ in re.finditer(r"(.)\1{7,}", text)) / max(length, 1)
    length_signal = min(length / 500.0, 1.0)
    score = 100.0 * (
        0.25 * length_signal
        + 0.30 * printable
        + 0.25 * min(alnum / 0.55, 1.0)
        + 0.20 * min(unique / 0.25, 1.0)
        - min(repeated * 20.0, 0.25)
    )
    return {
        "score": round(max(0.0, min(score, 100.0)), 2),
        "length": length,
        "printable_ratio": round(printable, 4),
        "alnum_ratio": round(alnum, 4),
        "unique_char_ratio": round(unique, 4),
        "long_repeat_runs_per_char": round(repeated, 6),
    }


def classify_text(text: str) -> dict[str, str]:
    """Weak script/keyword labels for triage, not validated language/domain inference."""
    letters = [ch for ch in text if ch.isalpha()]
    han = sum(1 for ch in letters if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in letters if "a" <= ch.casefold() <= "z")
    other = max(0, len(letters) - han - latin)
    if not letters:
        language = "und"
    elif han and latin and han / len(letters) >= 0.15 and latin / len(letters) >= 0.15:
        language = "mixed_zh_en"
    elif han / len(letters) >= 0.5:
        language = "zh"
    elif latin / len(letters) >= 0.5:
        language = "en"
    elif other / len(letters) >= 0.5:
        language = "other"
    else:
        language = "mixed"

    lower = text.casefold()
    # Require multiple actual code declarations/imports at line starts. Generic words
    # such as "return" or "import" inside prose no longer make an encyclopedia page code.
    code_patterns = (
        r'(?m)^\s*(?:async\s+)?def\s+\w+\s*\(',
        r'(?m)^\s*class\s+\w+\b',
        r'(?m)^\s*(?:export\s+)?function\s+\w+\s*\(',
        r'(?m)^\s*(?:from\s+[\w.]+\s+import|import\s+[\w.]+)',
        r'(?m)^\s*#include\s*[<"]',
        r'(?m)^\s*(?:const|let|var)\s+\w+\s*=',
        r'(?m)^\s*public\s+static\s+',
        r'(?m)^\s*package\s+[\w.]+;',
    )
    code_declaration_count = sum(len(re.findall(pattern, text)) for pattern in code_patterns)
    math_markers = (
        "∑", "∫", "√", "theorem", "proof", "equation", "matrix", "linear algebra",
        "algorithm", "topological sort", "greatest common divisor", "euclidean",
        "number theory", "方程", "定理", "证明", "算法", "拓扑排序", "最大公约数",
        "辗转相除法", "黄金比例", "数论", "图论", "整除", "几何", "代数", "勾股定理",
    )
    science_markers = (
        "experiment", "hypothesis", "molecule", "physics", "biology", "astronomy",
        "hydrogen", "chemical", "chemistry", "element", "atomic", "nuclear",
        "实验", "假设", "分子", "物理", "生物", "天文学", "氢", "化学", "元素", "原子",
    )
    if code_declaration_count >= 2:
        domain = "code"
    elif sum(marker in lower for marker in math_markers) >= 2:
        domain = "math"
    elif sum(marker in lower for marker in science_markers) >= 2:
        domain = "science"
    else:
        domain = "general"

    adult_markers = (
        "av女优", "av女優", "成人影片", "成人视频", "成人dvd", "成人视频",
        "无码作品", "無碼作品", "色情", "性交", "成人游戏", "成人遊戲",
        "adult video", "pornography", "pornographic", "アダルトビデオ",
    )
    content_flags = ["adult_industry"] if any(marker in lower for marker in adult_markers) else []
    return {
        "language": language,
        "domain": domain,
        "method": "unicode-script-and-high-precision-keyword-heuristic",
        "content_flags": content_flags,
    }


def load_source_metadata(path: Path | None) -> dict:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("source metadata must be a JSON object keyed by input path or '*'")
    return data


def source_record(path: Path, metadata: dict) -> dict:
    entry = metadata.get(str(path), metadata.get(path.name, metadata.get("*", {})))
    if not isinstance(entry, dict):
        raise TypeError(f"source metadata for {path} must be an object")
    return {
        "path": str(path),
        "sha256": digest_file(path),
        "source_id": entry.get("source_id", "unregistered"),
        "source_url": entry.get("source_url"),
        "dataset_revision": entry.get("dataset_revision"),
        "config": entry.get("config"),
        "category": entry.get("category"),
        "license": entry.get("license", "unknown"),
        "license_url": entry.get("license_url"),
        "terms_url": entry.get("terms_url"),
        "attribution": entry.get("attribution"),
        "collected_at": entry.get("collected_at"),
        "license_review_status": entry.get("license_review_status", "unverified"),
        "reviewed_by": entry.get("reviewed_by"),
        "notes": entry.get("notes"),
    }


def load_source_review_register(path: Path | None) -> dict[str, dict] | None:
    """Load human-reviewed source rights keyed by the exact stable source_id."""
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise TypeError("source review register must be a non-empty JSON object keyed by source_id")
    allowed_statuses = {"pending", "verified", "rejected", "unverified"}
    for source_id, entry in data.items():
        if not isinstance(source_id, str) or not source_id.strip() or not isinstance(entry, dict):
            raise TypeError("source review register entries must be objects keyed by non-empty source_id")
        if entry.get("source_id") != source_id:
            raise ValueError(f"{source_id}: entry source_id must match its registry key")
        for field in ("source_url", "license", "license_url", "dataset_revision", "collected_at"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{source_id}: missing required source review field {field}")
        configs = entry.get("configs")
        if not isinstance(configs, list) or not configs or any(
            not isinstance(config, str) or not config for config in configs
        ):
            raise ValueError(f"{source_id}: configs must be a non-empty list of strings")
        status = entry.get("license_review_status", "unverified")
        if not isinstance(status, str) or status not in allowed_statuses:
            raise ValueError(f"{source_id}: invalid license_review_status {status!r}")
        reviewer = entry.get("reviewed_by")
        if status == "verified" and (not isinstance(reviewer, str) or not reviewer.strip()):
            raise ValueError(f"{source_id}: reviewed_by is required for verified status")
    return data


def merge_record_source(
    record_source: object,
    provenance: dict,
    source_review_register: dict[str, dict] | None = None,
) -> dict:
    """Merge shard provenance and optionally apply an ID-keyed human review register."""
    row = record_source if isinstance(record_source, dict) else {}
    merged = {key: value for key, value in provenance.items() if key not in ("path", "sha256")}
    merged.update({key: value for key, value in row.items() if value is not None})
    source_id = row.get("source_id") or provenance.get("source_id", "unregistered")
    merged["source_id"] = source_id
    row_license = row.get("declared_license") or row.get("license")
    merged["license"] = row_license or provenance.get("license", "unknown")

    mismatched_metadata = source_id != provenance.get("source_id") or any(
        row.get(field) is not None
        and provenance.get(reference) is not None
        and row.get(field) != provenance.get(reference)
        for field, reference in (
            ("source_url", "source_url"),
            ("config", "config"),
            ("dataset_revision", "dataset_revision"),
        )
    ) or (
        row_license is not None
        and provenance.get("license") not in (None, "unknown", row_license)
    )

    if source_review_register is not None:
        review = source_review_register.get(source_id)
        if review is None:
            merged["license_review_status"] = "pending"
            merged["reviewed_by"] = None
            merged["notes"] = (
                f"No source review register entry exists for source_id {source_id!r}; "
                "training selection remains blocked."
            )
            return merged

        row_revision = row.get("dataset_revision")
        row_config = row.get("config")
        effective_config = row_config if isinstance(row_config, str) and row_config else "default-config"
        reviewed_configs = review["configs"]
        metadata_matches = (
            review.get("source_id") == source_id
            and row_revision == review.get("dataset_revision")
            and effective_config in reviewed_configs
            and row_license == review.get("license")
            and row.get("source_url") == review.get("source_url")
        )
        for field in ("source_url", "license", "license_url", "terms_url", "attribution"):
            value = review.get(field)
            if value is not None:
                merged[field] = value
        if metadata_matches:
            status = review.get("license_review_status", "unverified")
            merged["license_review_status"] = status
            merged["reviewed_by"] = review.get("reviewed_by") if status == "verified" else None
            merged["notes"] = review.get("notes")
        else:
            merged["license_review_status"] = "pending"
            merged["reviewed_by"] = None
            merged["notes"] = (
                "Source review register did not match the row's source URL, declared license, "
                "dataset revision, or config; source remains pending."
            )
        return merged

    if mismatched_metadata:
        merged["license_review_status"] = "pending"
        merged["reviewed_by"] = None
        merged["notes"] = (
            "Row-level source ID differs from shard-level registry identity; "
            "source-specific license review remains pending."
        )
    else:
        merged["license_review_status"] = provenance.get("license_review_status", "unverified")
        merged["reviewed_by"] = provenance.get("reviewed_by")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-chars", type=int, default=100_000)
    parser.add_argument("--train-ratio", type=float, default=0.98)
    parser.add_argument("--validation-ratio", type=float, default=0.01)
    parser.add_argument("--dataset-id", default=None, help="Stable corpus release identifier")
    parser.add_argument("--dataset-version", default=None, help="Immutable corpus release version")
    parser.add_argument("--source-metadata", type=Path, default=None,
                        help="JSON mapping input path, basename, or * to source/license metadata")
    parser.add_argument("--source-review-register", type=Path, default=None,
                        help="Human-reviewed JSON registry keyed by exact source_id")
    parser.add_argument("--near-duplicate-distance", type=int, default=3,
                        help="SimHash Hamming threshold (0-7); use 0 to disable practical near matching.")
    parser.add_argument("--progress-interval", type=int, default=10_000,
                        help="Emit JSON progress after this many non-empty input records.")
    args = parser.parse_args()
    if args.min_chars < 1 or args.max_chars < args.min_chars:
        raise ValueError("invalid character length limits")
    if not 0 < args.train_ratio < 1 or not 0 < args.validation_ratio < 1:
        raise ValueError("split ratios must be between zero and one")
    if args.train_ratio + args.validation_ratio >= 1:
        raise ValueError("train + validation ratios must be below one")
    if not 0 <= args.near_duplicate_distance <= 7:
        raise ValueError("near-duplicate distance must be between 0 and 7")
    if args.progress_interval < 1:
        raise ValueError("progress interval must be at least one")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seen_exact: set[str] = set()
    near_index = NearDuplicateIndex(args.near_duplicate_distance)
    outputs = {
        name: (args.output_dir / f"{name}.jsonl").open("w", encoding="utf-8")
        for name in ("train", "validation", "test")
    }
    counts: Counter[str] = Counter()
    quality_totals: Counter[str] = Counter()
    quality_score_sum = 0.0
    language_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    content_flag_counts: Counter[str] = Counter()
    source_metadata = load_source_metadata(args.source_metadata)
    source_review_register = load_source_review_register(args.source_review_register)
    source_records = []
    source_registry: dict[str, dict] = {}
    started_at = time.monotonic()
    last_progress = 0
    current_input = None

    def emit_progress(force: bool = False) -> None:
        nonlocal last_progress
        processed = counts["input"]
        if processed == last_progress or (not force and processed % args.progress_interval != 0):
            return
        elapsed = max(time.monotonic() - started_at, 1e-9)
        print(json.dumps({
            "event": "curation_progress",
            "current_file": current_input,
            "processed_input_documents": processed,
            "documents_per_second": round(processed / elapsed, 2),
            "elapsed_seconds": round(elapsed, 2),
            "exact_duplicates": counts["duplicates_exact"],
            "near_duplicates": counts["duplicates_near"],
            "accepted_train": counts["train"],
            "accepted_validation": counts["validation"],
            "accepted_test": counts["test"],
        }, ensure_ascii=False), flush=True)
        last_progress = processed

    try:
        for path in args.input:
            current_input = str(path)
            provenance = source_record(path, source_metadata)
            source_records.append(provenance)
            with path.open("r", encoding="utf-8", errors="strict") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    counts["input"] += 1
                    emit_progress()
                    record = json.loads(line)
                    text = record.get("text")
                    if not isinstance(text, str):
                        counts["missing_text"] += 1
                        continue
                    cleaned = unicodedata.normalize("NFC", text).strip()
                    if len(cleaned) < args.min_chars or len(cleaned) > args.max_chars:
                        counts["length_filtered"] += 1
                        continue
                    if "\ufffd" in cleaned or "\x00" in cleaned:
                        counts["encoding_filtered"] += 1
                        continue
                    normalized = normalize(cleaned)
                    key = digest(normalized)
                    if key in seen_exact:
                        counts["duplicates_exact"] += 1
                        continue
                    fingerprint = simhash64(normalized)
                    match = near_index.find_match(fingerprint)
                    if match is not None:
                        counts["duplicates_near"] += 1
                        continue
                    seen_exact.add(key)
                    near_index.add(fingerprint)
                    quality = quality_score(cleaned)
                    record["text"] = cleaned
                    record["quality"] = quality
                    record["classification"] = classify_text(cleaned)
                    language_counts[record["classification"]["language"]] += 1
                    domain_counts[record["classification"]["domain"]] += 1
                    content_flag_counts.update(record["classification"].get("content_flags", []))
                    row_source = merge_record_source(
                        record.get("source"), provenance, source_review_register
                    )
                    record["source"] = row_source
                    source_id = row_source["source_id"]
                    registry_entry = source_registry.setdefault(source_id, {
                        "source_id": source_id, "source_urls": [], "licenses": [],
                        "license_review_status": "verified" if row_source["license_review_status"] == "verified" else "pending",
                        "dataset_revisions": [], "configs": [], "categories": [],
                        "input_files": [], "observed_records": 0,
                    })
                    for field, value in (
                        ("source_urls", row_source.get("source_url")),
                        ("licenses", row_source.get("license")),
                        ("dataset_revisions", row_source.get("dataset_revision")),
                        ("configs", row_source.get("config")),
                        ("categories", row_source.get("category") or row_source.get("primary_category")),
                        ("input_files", str(path)),
                    ):
                        if value is not None and value not in registry_entry[field]:
                            registry_entry[field].append(value)
                    registry_entry["observed_records"] += 1
                    if row_source["license_review_status"] != "verified":
                        registry_entry["license_review_status"] = "pending"
                    if len(registry_entry["licenses"]) > 1 or len(registry_entry["source_urls"]) > 1:
                        registry_entry["license_review_status"] = "pending"
                    split = assign_split(key, args.train_ratio, args.validation_ratio)
                    record["split"] = split
                    outputs[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[split] += 1
                    quality_totals["scored"] += 1
                    quality_score_sum += float(quality["score"])
                    if float(quality["score"]) < 40:
                        quality_totals["below_40"] += 1
                    elif float(quality["score"]) < 70:
                        quality_totals["40_to_69"] += 1
                    else:
                        quality_totals["70_plus"] += 1
            emit_progress(force=True)
    finally:
        for handle in outputs.values():
            handle.close()

    manifest = {
        "format_version": 3,
        "dataset": {
            "id": args.dataset_id,
            "version": args.dataset_version,
        },
        "outputs": {
            f"{name}.jsonl": {
                "sha256": digest_file(args.output_dir / f"{name}.jsonl"),
                "records": counts[name],
            }
            for name in ("train", "validation", "test")
        },
        "inputs": source_records,
        "provenance": {
            "metadata_file": str(args.source_metadata) if args.source_metadata else None,
            "source_review_register_file": (
                str(args.source_review_register) if args.source_review_register else None
            ),
            "registered_sources": sum(1 for source_id in source_registry if source_id != "unregistered"),
            "declared_verified_license_sources": sum(1 for item in source_registry.values() if item["license_review_status"] == "verified"),
            "unverified_or_unknown_license_sources": sum(1 for item in source_registry.values() if item["license_review_status"] != "verified"),
            "sources": [source_registry[key] for key in sorted(source_registry)],
            "note": "Row-level source identities are retained; shard-level review status is not inherited by a different source ID. Metadata is recorded as supplied and not independently verified.",
        },
        "classification": {
            "method": "Unicode script ratios and domain keyword/code-marker heuristics",
            "language_counts": dict(language_counts),
            "domain_counts": dict(domain_counts),
            "content_flag_counts": dict(content_flag_counts),
            "note": "Weak heuristic labels; audit samples and replace with validated classifiers before relying on domain proportions.",
        },
        "filters": {"min_chars": args.min_chars, "max_chars": args.max_chars,
                    "replacement_char": "reject", "null_byte": "reject"},
        "deduplication": {
            "exact": "SHA-256 of NFKC + whitespace-collapsed + casefolded text",
            "near": {
                "algorithm": "64-bit character 3-gram SimHash + threshold-adaptive LSH",
                "max_hamming_distance": args.near_duplicate_distance,
                "candidate_index": f"{near_index.band_count} disjoint bands with widths {near_index.band_widths}; compare candidate fingerprints exactly",
                "note": "Surface-form similarity heuristic; not semantic deduplication.",
            },
        },
        "quality_scoring": {
            "method": "rule-based length, printable, alphanumeric, character-diversity and repeated-run signals",
            "mean_score": round(quality_score_sum / max(quality_totals["scored"], 1), 2),
            "score_buckets": {
                "below_40": quality_totals["below_40"],
                "40_to_69": quality_totals["40_to_69"],
                "70_plus": quality_totals["70_plus"],
            },
            "note": "Triage score only; does not assess factuality, coherence, source rights or semantic quality.",
        },
        "split": {"method": "stable hash of normalized document", "train": args.train_ratio,
                  "validation": args.validation_ratio,
                  "test": 1 - args.train_ratio - args.validation_ratio},
        "counts": dict(counts),
        "limitations": [
            "SimHash detects surface-form similarity, not semantic duplicates or paraphrases.",
            "No language identification or domain-specific quality classifier.",
            "Source license and collection provenance must be audited separately.",
            "Benchmark contamination checks remain a separate required gate.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(dict(counts), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
