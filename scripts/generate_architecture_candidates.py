"""Generate the reproducible 1,000-candidate AGI-100M static search manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agi_ai.architecture_search import build_candidate_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-parameters", type=int, default=10_000_000)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--candidates-per-family", type=int, default=100)
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("configs/architecture_search/candidates-10m-v1.jsonl"),
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path("configs/architecture_search/summary-10m-v1.json"),
    )
    args = parser.parse_args()

    manifest = build_candidate_manifest(
        target_parameters=args.target_parameters,
        tolerance=args.tolerance,
        candidates_per_family=args.candidates_per_family,
    )
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for candidate in manifest["candidates"]:
            handle.write(json.dumps(candidate, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {key: value for key, value in manifest.items() if key != "candidates"}
    args.output_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"generated={manifest['candidate_count']} "
        f"families={manifest['family_count']} "
        f"unique_configs={manifest['unique_configuration_count']} "
        f"output={args.output_jsonl}"
    )


if __name__ == "__main__":
    main()
