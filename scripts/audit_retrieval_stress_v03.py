"""Audit every split's absent-key distribution and shortcut leakage."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.architecture_retrieval_stress_v03 import _assignments, build_suite, parse_prompt
from scripts.retrieval_pointer_v03 import append_unknown_query


def audit_suite(seed: int = 17, examples_per_fact_count: int = 4) -> dict[str, Any]:
    suite = build_suite(seed, examples_per_fact_count)
    train_rows = suite["train"]
    assignment_rows = suite["assignment_ood"]
    train_assignments = _assignments(train_rows)
    assignment_assignments = _assignments(assignment_rows)
    train_keys = {key for row in train_rows for key, _ in parse_prompt(row.prompt)[0]}
    assignment_keys = {key for row in assignment_rows for key, _ in parse_prompt(row.prompt)[0]}
    key_ood_keys = {key for row in suite["key_ood"] for key, _ in parse_prompt(row.prompt)[0]}
    fact_counts = {
        name: sorted({len(parse_prompt(row.prompt)[0]) for row in rows})
        for name, rows in suite.items()
    }

    # Mirror the runner's disjoint train/held-out unknown-key construction.
    canonical_eval_unknown = {
        row.sample_id.removesuffix("-unknown").rsplit("-", 1)[-1]: row.metadata["target_key"]
        for row in suite["unknown_ood"]
    }
    heldout_unknown_keys = set(canonical_eval_unknown.values())
    unknown_keys_by_split: dict[str, list[str]] = {}
    unknown_absent_by_split: dict[str, bool] = {}
    unknown_shape_by_split: dict[str, bool] = {}
    unknown_metadata_matches_by_split: dict[str, bool] = {}

    for split, rows in suite.items():
        if split == "unknown_ood":
            unknown_rows = [(row.prompt, row.metadata) for row in rows]
        else:
            unknown_rows = []
            reserved_keys = set(heldout_unknown_keys) if split == "train" else set()
            for row in rows:
                metadata = dict(row.metadata)
                serial = row.sample_id.rsplit("-", 1)[-1]
                explicit_key = canonical_eval_unknown.get(serial) if split in {"assignment_ood", "format_ood"} else None
                prompt = append_unknown_query(
                    row.prompt, absent_key=explicit_key, reserved_keys=reserved_keys
                )
                facts, query = parse_prompt(prompt)
                reserved_keys.add(query)
                metadata.update({
                    "target_index": "-1", "target_key": query,
                    "target_value": "", "answerable": "false",
                })
                unknown_rows.append((prompt, metadata))
        keys = []
        absent = []
        shape = []
        metadata_matches = []
        for prompt, metadata in unknown_rows:
            facts, query = parse_prompt(prompt)
            keys.append(query)
            absent.append(query not in {key for key, _ in facts})
            shape.append(
                len(query) == len(facts[0][0])
                and query[:-3] == facts[0][0][:-3]
                and query[-3:].isdigit()
                and int(query[-3:]) < 64
            )
            metadata_matches.append(
                metadata.get("target_key") == query
                and metadata.get("answerable") == "false"
                and metadata.get("target_index") == "-1"
            )
        unknown_keys_by_split[split] = keys
        unknown_absent_by_split[split] = all(absent)
        unknown_shape_by_split[split] = all(shape)
        unknown_metadata_matches_by_split[split] = all(metadata_matches)

    # Cross-split leakage: a model must not see the same absent query key in
    # training and then receive credit for recognizing it as unknown at test.
    unknown_key_sets = {name: set(keys) for name, keys in unknown_keys_by_split.items()}
    cross_split_overlaps = {}
    split_names = list(unknown_key_sets)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1:]:
            overlap = sorted(unknown_key_sets[left] & unknown_key_sets[right])
            cross_split_overlaps[f"{left}__{right}"] = overlap

    findings: list[dict[str, str]] = []
    def finding(code: str, severity: str, detail: str) -> None:
        findings.append({"code": code, "severity": severity, "detail": detail})

    if len(train_rows) < 48:
        finding("TRAINING_SET_TOO_SMALL_FOR_GENERALIZATION", "warning",
                f"{len(train_rows)} answerable training examples before unknown augmentation")
    if train_assignments & assignment_assignments:
        finding("ASSIGNMENT_OVERLAP", "blocker",
                f"{len(train_assignments & assignment_assignments)} overlapping key-value assignments")
    if train_keys != assignment_keys:
        finding("ASSIGNMENT_KEY_VOCAB_MISMATCH", "blocker",
                "assignment OOD does not reuse the training key vocabulary")
    if train_keys & key_ood_keys:
        finding("KEY_OOD_NAMESPACE_OVERLAP", "blocker",
                f"{len(train_keys & key_ood_keys)} overlapping keys")

    for pair, overlap in cross_split_overlaps.items():
        left, right = pair.split("__")
        # Assignment, alternate-format, and unknown_ood are paired views of
        # the same held-out examples; their shared keys are intentional.
        if overlap and "train" in {left, right}:
            finding("UNKNOWN_KEY_TRAIN_TEST_OVERLAP", "blocker",
                    f"{pair}: {len(overlap)} shared absent query keys; sample={overlap[:8]}")

    for split, keys in unknown_keys_by_split.items():
        if len(set(keys)) != len(keys):
            finding(f"UNKNOWN_QUERY_COLLAPSE_{split.upper()}", "blocker",
                    f"{len(set(keys))} unique absent keys for {len(keys)} examples")
        if not unknown_absent_by_split[split]:
            finding(f"UNKNOWN_KEY_PRESENT_{split.upper()}", "blocker",
                    "an unknown query key exists in its fact list")
        if not unknown_shape_by_split[split]:
            finding(f"UNKNOWN_KEY_SHAPE_MISMATCH_{split.upper()}", "blocker",
                    "unknown key differs from the split's namespace or 000-063 suffix distribution")
        if not unknown_metadata_matches_by_split[split]:
            finding(f"UNKNOWN_METADATA_MISMATCH_{split.upper()}", "blocker",
                    "unknown target_key/answerable/target_index metadata disagrees with prompt")



    return {
        "schema_version": "retrieval-stress-audit-v06",
        "seed": seed,
        "examples_per_fact_count": examples_per_fact_count,
        "split_counts": {name: len(rows) for name, rows in suite.items()},
        "fact_count_coverage": fact_counts,
        "unknown_query_counts": {name: len(keys) for name, keys in unknown_keys_by_split.items()},
        "unknown_query_unique_counts": {name: len(set(keys)) for name, keys in unknown_keys_by_split.items()},
        "unknown_keys_absent_from_facts": unknown_absent_by_split,
        "unknown_key_shape_matches": unknown_shape_by_split,
        "unknown_metadata_matches": unknown_metadata_matches_by_split,
        "unknown_key_cross_split_overlap_counts": {
            pair: len(keys) for pair, keys in cross_split_overlaps.items()
        },
        "unknown_key_cross_split_overlaps": cross_split_overlaps,
        "train_assignment_overlap_count": len(train_assignments & assignment_assignments),
        "train_key_vocab_size": len(train_keys),
        "assignment_ood_key_vocab_size": len(assignment_keys),
        "key_ood_key_vocab_size": len(key_ood_keys),
        "findings": findings,
        "status": "BLOCKED" if any(x["severity"] == "blocker" for x in findings) else "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--examples-per-fact-count", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_suite(args.seed, args.examples_per_fact_count)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
