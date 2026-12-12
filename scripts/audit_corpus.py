"""Create deterministic, memory-bounded stratified human-audit samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stratified_sample(
    paths: list[Path], per_stratum: int, seed: int
) -> tuple[list[dict], dict, int]:
    """Stream JSONL inputs and retain only a reservoir per language/domain stratum."""
    if per_stratum < 1:
        raise ValueError("per-stratum sample size must be positive")

    reservoirs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    rngs: dict[tuple[str, str], random.Random] = {}
    populations: dict[tuple[str, str], int] = defaultdict(int)
    total_rows = 0

    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise TypeError(f"{path}:{line_number} must be an object with string text")

                classification = row.get("classification") or {}
                language = str(classification.get("language", "missing"))
                domain = str(classification.get("domain", "missing"))
                key = (language, domain)
                populations[key] += 1
                total_rows += 1

                if key not in rngs:
                    rngs[key] = random.Random(f"{seed}:{language}:{domain}")
                reservoir = reservoirs[key]
                item = {
                    "text": row["text"],
                    "source": row.get("source", {}),
                    "input_split": row.get("split"),
                    "input_file": str(path),
                    "predicted_language": language,
                    "predicted_domain": domain,
                    "predicted_content_flags": list(classification.get("content_flags", [])),
                    "audited_language": None,
                    "audited_domain": None,
                    "audit_notes": "",
                }
                seen = populations[key]
                if len(reservoir) < per_stratum:
                    reservoir.append(item)
                else:
                    replacement = rngs[key].randrange(seen)
                    if replacement < per_stratum:
                        reservoir[replacement] = item

    selected = []
    report = {}
    for key in sorted(populations):
        chosen = sorted(
            reservoirs[key],
            key=lambda item: (item.get("text", ""), item.get("input_file", "")),
        )
        population = populations[key]
        sampled = len(chosen)
        # Horvitz-Thompson expansion factor for this predicted-label stratum.
        weight = population / sampled
        stratum = f"{key[0]}|{key[1]}"
        for item in chosen:
            item["audit_stratum"] = stratum
            item["audit_stratum_population"] = population
            item["audit_stratum_sampled"] = sampled
            item["audit_sampling_weight"] = weight
        report[stratum] = {
            "population": population,
            "sampled": sampled,
            "sampling_weight": weight,
        }
        selected.extend(chosen)
    return selected, report, total_rows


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

    selected, strata, population = stratified_sample(args.input, args.per_stratum, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report_path = args.report or args.output.with_suffix(".report.json")
    report = {
        "method": "deterministic-stratified-reservoir-sampling",
        "seed": args.seed,
        "per_stratum_cap": args.per_stratum,
        "population": population,
        "sample_count": len(selected),
        "input_sha256": {str(path): sha256_file(path) for path in args.input},
        "strata": strata,
        "weighting": "Each row carries population/sample expansion weight for its predicted language×domain stratum.",
        "labeling_instructions": (
            "Fill audited_language and audited_domain independently of predicted labels; "
            "use 'uncertain' when a human label cannot be assigned."
        ),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"population": population, "sample_count": len(selected),
                      "strata": len(strata), "report": str(report_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
