"""Prepare a pinned, held-out AMA-Bench test manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from agi_ai.ama_bench import prepare_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = prepare_manifest(
        args.input, args.output_dir, max_episodes=args.max_episodes, seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
