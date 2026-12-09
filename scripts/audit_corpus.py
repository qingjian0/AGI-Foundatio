"""Create deterministic, stratified human-audit samples from filtered corpus JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise TypeError(f"{path}:{line_number} must be an object with string text")
                row["_audit_input"] = str(path)
                rows.append(row)
    return rows


def stratified_sample(rows: list[dict], per_stratum: int, seed: int) -> tuple[list[dict], dict]:
    if per_stratum < 1:
        raise ValueError("per-stratum sample size must be positive")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        classification = row.get("classification") or {}
        language = str(classification.get("language", "missing"))
        domain = str(classification.get("domain", "missing"))
        groups[(language, domain)].append(row)

    selected = []
    report = {}
    for key in sorted(groups):
        members = groups[key]
        rng = random.Random(f"{seed}:{key[0]}:{key[1]}")
        chosen = sorted(rng.sample(members, min(per_stratum, len(members))),
                         key=lambda item: (item.get("text", ""), item.get("_audit_input", "")))
        report[f"{key[0]}|{key[1]}"] = {
            "population": len(members),
            "sampled": len(chosen),
        }
        for row in chosen:
            selected.append({
                "text": row["text"],
                "source": row.get("source", {}),
                "input_split": row.get("split"),
                "input_file": row.get("_audit_input"),
                "predicted_language": key[0],
                "predicted_domain": key[1],
                "audited_language": None,
                "audited_domain": None,
                "audit_notes": "",
            })
    return selected, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True,
                        help="Filtered train/validation/test JSONL files")
    parser.add_argument("--output", type=Path, required=True, help="Audit sample JSONL output")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON summary path")
    parser.add_argument("--per-stratum", type=int, default=50)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    missing = [str(path) for path in args.input if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"input files not found: {missing}")
    rows = load_rows(args.input)
    selected, strata = stratified_sample(rows, args.per_stratum, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\\n")
    report = {
        "method": "deterministic-stratified-random-sampling",
        "seed": args.seed,
        "per_stratum_cap": args.per_stratum,
        "population": len(rows),
        "sample_count": len(selected),
        "input_sha256": {str(path): sha256_file(path) for path in args.input},
        "strata": strata,
        "labeling_instructions": (
            "Fill audited_language and audited_domain independently of predicted labels; "
            "use 'uncertain' when a human label cannot be assigned."
        ),
    }
    report_path = args.report or args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n",
                           encoding="utf-8")
    print(json.dumps({"population": len(rows), "sample_count": len(selected),
                      "strata": len(strata), "report": str(report_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
