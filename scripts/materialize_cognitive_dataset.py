"""Materialize deterministic cognitive benchmark JSONL files and a manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from agi_ai.benchmark import TaskExample, build_suite

GENERATOR_VERSION = "uagi-025-dataset-v1"
VALID_SPLITS = {"train", "dev", "test", "ood"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalized_prompt(prompt: str) -> str:
    """Normalize formatting only; preserve values and semantic structure."""
    return re.sub(r"\s+", " ", prompt).strip().casefold()


def _example_id(example: TaskExample) -> str:
    payload = f"{example.task}\x00{example.split}\x00{example.prompt}\x00{example.target}"
    return _sha256(payload.encode("utf-8"))[:24]


def _record(example: TaskExample) -> dict[str, object]:
    return {
        "example_id": _example_id(example),
        "task": example.task,
        "split": example.split,
        "prompt": example.prompt,
        "target": example.target,
        "metadata": dict(sorted(example.metadata.items())),
    }


def validate_examples(examples: Iterable[TaskExample]) -> list[TaskExample]:
    """Validate split labels and reject exact or formatting-normalized prompt duplicates."""
    items = list(examples)
    seen_exact: dict[tuple[str, str], str] = {}
    seen_normalized: dict[tuple[str, str], str] = {}
    for item in items:
        if item.split not in VALID_SPLITS:
            raise ValueError(f"unsupported split: {item.split}")
        if not item.task or not item.prompt.strip() or not item.target:
            raise ValueError("task, prompt, and target must be non-empty")
        if not item.prompt.endswith("<ANSWER>"):
            raise ValueError("each prompt must end with <ANSWER>")
        exact_key = (item.task, item.prompt)
        normalized_key = (item.task, _normalized_prompt(item.prompt))
        if exact_key in seen_exact:
            raise ValueError(
                f"exact duplicate prompt: {item.task} ({seen_exact[exact_key]} and {item.split})"
            )
        if normalized_key in seen_normalized:
            raise ValueError(
                f"normalized near-duplicate prompt: {item.task} "
                f"({seen_normalized[normalized_key]} and {item.split})"
            )
        seen_exact[exact_key] = item.split
        seen_normalized[normalized_key] = item.split
    return items


def materialize_dataset(
    examples: Iterable[TaskExample],
    output_dir: str | Path,
    *,
    seed: int,
    generator_version: str = GENERATOR_VERSION,
) -> dict[str, object]:
    """Write one JSONL per split and a deterministic provenance manifest."""
    items = validate_examples(examples)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    split_manifest: dict[str, object] = {}
    task_counts: dict[str, dict[str, int]] = {}
    for split in sorted(VALID_SPLITS):
        selected = [item for item in items if item.split == split]
        payload = "".join(
            json.dumps(_record(item), ensure_ascii=False, sort_keys=True) + "\n"
            for item in selected
        ).encode("utf-8")
        filename = f"{split}.jsonl"
        (destination / filename).write_bytes(payload)
        split_manifest[split] = {
            "file": filename,
            "count": len(selected),
            "sha256": _sha256(payload),
        }
        task_counts[split] = dict(sorted(Counter(x.task for x in selected).items()))

    manifest: dict[str, object] = {
        "generator_version": generator_version,
        "seed": seed,
        "total_examples": len(items),
        "split_counts": {name: data["count"] for name, data in split_manifest.items()},
        "task_counts": task_counts,
        "splits": split_manifest,
        "prompt_policy": (
            "Only prompt is model input. split, example_id, task metadata, "
            "generator metadata, and manifest fields are not prompt tokens."
        ),
        "duplicate_policy": "reject exact and whitespace/case-normalized prompt duplicates per task across all splits",
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    (destination / "manifest.json").write_bytes(manifest_bytes)
    manifest["manifest_sha256"] = _sha256(manifest_bytes)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples-per-task", type=int, default=32)
    args = parser.parse_args()
    train, ood = build_suite(args.seed, args.examples_per_task)
    # V0 exposes train and OOD only. dev/test remain explicit empty splits until
    # disjoint split-specific generators are implemented; never relabel samples.
    manifest = materialize_dataset(
        [*train, *ood], args.output_dir, seed=args.seed
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
