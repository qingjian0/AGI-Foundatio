"""Audit retrieval stress v0.3 for split balance and shortcut leakage."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.architecture_retrieval_stress_v03 import (
    _assignments, build_suite, parse_prompt,
)


def audit_suite(seed: int = 17, examples_per_fact_count: int = 4) -> dict[str, Any]:
    suite = build_suite(seed, examples_per_fact_count)
    unknown_rows = suite["unknown_ood"]
    unknown_queries = [parse_prompt(row.prompt)[1] for row in unknown_rows]
    unknown_unique = sorted(set(unknown_queries))
    unknown_namespace_matches = all(
        query[:-3] == parse_prompt(row.prompt)[0][0][0][:-3]
        and len(query) == len(parse_prompt(row.prompt)[0][0][0])
        and query[-3:].isdigit()
        and int(query[-3:]) < 64
        for row, query in zip(unknown_rows, unknown_queries)
    )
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
    findings = []
    unknown_keys_absent = all(
        query not in {key for key, _ in parse_prompt(row.prompt)[0]}
        for row, query in zip(unknown_rows, unknown_queries)
    )
    if len(unknown_unique) != len(unknown_queries):
        findings.append({
            "code": "UNKNOWN_QUERY_COLLAPSE",
            "severity": "blocker",
            "detail": (
                f"{len(unknown_unique)} unique absent query keys for "
                f"{len(unknown_queries)} unknown_ood examples"
            ),
        })
    if len(train_rows) < 48:
        findings.append({
            "code": "TRAINING_SET_TOO_SMALL_FOR_GENERALIZATION",
            "severity": "warning",
            "detail": f"{len(train_rows)} answerable training examples before unknown augmentation",
        })
    if not unknown_namespace_matches:
        findings.append({
            "code": "UNKNOWN_KEY_NAMESPACE_SHORTCUT",
            "severity": "blocker",
            "detail": "unknown query keys must match the facts namespace and key shape",
        })
    if not unknown_keys_absent:
        findings.append({
            "code": "UNKNOWN_KEY_PRESENT_IN_FACTS",
            "severity": "blocker",
            "detail": "at least one unknown query key is present in its fact list",
        })
    if train_assignments & assignment_assignments:
        findings.append({
            "code": "ASSIGNMENT_OVERLAP",
            "severity": "blocker",
            "detail": f"{len(train_assignments & assignment_assignments)} overlapping key-value assignments",
        })
    if train_keys != assignment_keys:
        findings.append({
            "code": "ASSIGNMENT_KEY_VOCAB_MISMATCH",
            "severity": "blocker",
            "detail": "assignment OOD does not reuse the training key vocabulary",
        })
    if train_keys & key_ood_keys:
        findings.append({
            "code": "KEY_OOD_NAMESPACE_OVERLAP",
            "severity": "blocker",
            "detail": f"{len(train_keys & key_ood_keys)} overlapping keys",
        })
    return {
        "schema_version": "retrieval-stress-audit-v03",
        "seed": seed,
        "examples_per_fact_count": examples_per_fact_count,
        "split_counts": {name: len(rows) for name, rows in suite.items()},
        "fact_count_coverage": fact_counts,
        "unknown_ood_examples": len(unknown_rows),
        "unknown_ood_unique_query_keys": len(unknown_unique),
        "unknown_ood_query_keys": unknown_unique,
        "unknown_keys_absent_from_facts": unknown_keys_absent,
        "unknown_key_namespace_matches": unknown_namespace_matches,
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
