"""Deterministic zh/en quota selection and per-language train/validation/test splits."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def classify_language(text: str) -> str:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return "other"
    han = sum("\u4e00" <= char <= "\u9fff" for char in letters)
    latin = sum("a" <= char.casefold() <= "z" for char in letters)
    if han / len(letters) >= 0.5:
        return "zh"
    if latin / len(letters) >= 0.5:
        return "en"
    return "other"


LANGUAGE_ALIASES = {
    "zh": "zh", "zh-cn": "zh", "zh-tw": "zh", "chinese": "zh",
    "en": "en", "en-us": "en", "en-gb": "en", "english": "en",
}


def classify_record_language(record: dict) -> tuple[str, str, str]:
    """Prefer source-declared language while retaining heuristic disagreement data."""
    heuristic = classify_language(record["text"])
    declared = LANGUAGE_ALIASES.get(str(record.get("source_language", "")).casefold())
    if declared:
        return declared, heuristic, "source-metadata"
    return heuristic, heuristic, "unicode-script-ratio-heuristic"


def build_disagreement_audit_entry(
    record: dict, language: str, heuristic: str, method: str
) -> dict:
    """Return a compact, reviewable record for metadata/heuristic disagreements."""
    return {
        "document_id": record.get("document_id") or record.get("id"),
        "title": record.get("title"),
        "source_language": language,
        "heuristic_language": heuristic,
        "language_method": method,
        "text_preview": " ".join(record["text"].split())[:400],
        "review_status": "pending",
    }


def write_language_disagreement_audit(output_dir: Path, rows: list[dict]) -> Path:
    """Write disagreement entries as one valid JSON object per line."""
    path = output_dir / "language-disagreement-audit.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\\n")
    return path


def rank(record: dict, seed: int) -> str:
    return hashlib.sha256(
        f"{seed}:{record.get('document_id') or record.get('id') or record['text']}".encode()
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-docs-per-language", type=int, default=5000)
    parser.add_argument("--zh-ratio", type=float, default=0.5)
    parser.add_argument("--train-ratio", type=float, default=0.96)
    parser.add_argument("--validation-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.max_docs_per_language < 1 or not 0 < args.zh_ratio < 1:
        parser.error("document cap must be positive and zh ratio must be between zero and one")
    if not 0 < args.train_ratio < 1 or not 0 < args.validation_ratio < 1 or args.train_ratio + args.validation_ratio >= 1:
        parser.error("invalid split ratios")
    groups = defaultdict(list)
    input_counts = Counter()
    heuristic_counts = Counter()
    metadata_counts = Counter()
    metadata_disagreements = Counter()
    disagreement_audit = []
    for path in args.input:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                    raise TypeError(f"invalid text record at {path}:{number}")
                language, heuristic, method = classify_record_language(record)
                input_counts[language] += 1
                heuristic_counts[heuristic] += 1
                if method == "source-metadata":
                    metadata_counts[language] += 1
                    if heuristic != language:
                        metadata_disagreements[f"{language}->{heuristic}"] += 1
                        disagreement_audit.append(
                            build_disagreement_audit_entry(record, language, heuristic, method)
                        )
                if language in {"zh", "en"}:
                    record["classification"] = {
                        **(record.get("classification") or {}),
                        "language": language,
                        "language_method": method,
                        "heuristic_language": heuristic,
                        "metadata_heuristic_disagreement": method == "source-metadata"
                        and heuristic != language,
                    }
                    groups[language].append(record)
    if not groups["zh"] or not groups["en"]:
        raise ValueError("both zh and en documents are required")
    max_total = min(len(groups["zh"]) + len(groups["en"]), args.max_docs_per_language * 2)
    quotas = None
    for total in range(max_total, 1, -1):
        zh_quota = round(total * args.zh_ratio)
        candidate = {"zh": zh_quota, "en": total - zh_quota}
        if (
            min(candidate.values()) > 0
            and candidate["zh"] <= min(len(groups["zh"]), args.max_docs_per_language)
            and candidate["en"] <= min(len(groups["en"]), args.max_docs_per_language)
        ):
            quotas = candidate
            break
    if quotas is None:
        raise ValueError("available documents cannot satisfy non-empty language quotas")
    if not all(quotas.values()):
        raise ValueError("language quota produced an empty allocation")
    selected = {lang: sorted(rows, key=lambda row: rank(row, args.seed))[:quotas[lang]]
                for lang, rows in groups.items() if lang in quotas}
    output = {split: [] for split in ("train", "validation", "test")}
    for language, rows in selected.items():
        rows.sort(key=lambda row: rank(row, args.seed + 1))
        count = len(rows)
        if count < 3:
            raise ValueError(f"at least three {language} documents are required for non-empty splits")
        val_n = max(1, int(count * args.validation_ratio))
        test_n = max(1, count - int(count * args.train_ratio) - val_n)
        train_end = count - val_n - test_n
        for i, row in enumerate(rows):
            split = "train" if i < train_end else "validation" if i < train_end + val_n else "test"
            row["split"] = split
            row["language_stratum"] = language
            output[split].append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_counts = {}
    for split, rows in output.items():
        rows.sort(key=lambda row: (row["language_stratum"], rank(row, args.seed + 2)))
        with (args.output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        split_counts[split] = dict(Counter(row["language_stratum"] for row in rows))
    disagreement_audit.sort(key=lambda row: str(row.get("document_id") or row.get("title") or ""))
    with (args.output_dir / "language-disagreement-audit.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in disagreement_audit:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "format_version": 2,
        "seed": args.seed,
        "input_counts": dict(input_counts),
        "heuristic_language_counts": dict(heuristic_counts),
        "source_metadata_language_counts": dict(metadata_counts),
        "source_metadata_heuristic_disagreements": dict(metadata_disagreements),
        "source_metadata_heuristic_disagreement_records": len(disagreement_audit),
        "selected_counts": {lang: len(rows) for lang, rows in selected.items()},
        "actual_language_ratio_zh": len(selected["zh"]) / sum(map(len, selected.values())),
        "requested_zh_ratio": args.zh_ratio,
        "split_language_counts": split_counts,
        "language_detection": (
            "Prefer source_language metadata; retain Unicode script-ratio heuristic "
            "and record disagreements for audit."
        ),
    }
    (args.output_dir / "bilingual-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
