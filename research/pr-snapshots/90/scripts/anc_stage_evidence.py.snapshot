"""Audit ANC CPU regression logs without conflating historical and current commits.

Inputs are downloaded, completed Actions job logs. This checks the metrics in
the logs, not the authenticity of a log supplied by an untrusted party.
No missing field, skipped run, or successful CI conclusion grants capability
promotion. The synthetic scope never certifies GPU or language-model quality.
"""
import argparse
import ast
import json
import math
import re
from pathlib import Path

SEEDS = (17, 29, 43)


def records(log):
    result = []
    for line in log.splitlines():
        match = re.search(r"(?:^|Z\s+)(\{.*\})\s*$", line)
        if match:
            try:
                row = ast.literal_eval(match.group(1))
            except (ValueError, SyntaxError):
                continue
            if isinstance(row, dict):
                result.append(row)
    return result


def exactly(rows, keys, expected):
    actual = [tuple(row.get(key) for key in keys) for row in rows]
    return len(actual) == len(expected) and set(actual) == set(expected)


def number_ok(value, limit):
    return (type(value) in (float, int) and math.isfinite(value)
            and 0 <= value <= limit)


def audit(log, sha, conclusion):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("require exact 40-character SHA")
    # actions/checkout records the literal fetched commit in its git command.
    bound = bool(re.search(r"\bfetch\b[^\n]*\+" + sha + r":refs/", log))
    completed = conclusion == "success"
    rows = records(log)
    tree = [r for r in rows if "cases" in r and "max_error" in r]
    training = [r for r in rows if "seed" in r and "peak" in r and "direct" in r]
    memory = [r for r in rows if "shuffled" in r and "counts" in r]
    hops = [r for r in rows if "hops" in r and "chains" in r]
    def memory_ok(row):
        c = row.get("counts", {})
        return (row.get("maps") == 256 and row.get("train_direct") == 80
                and row.get("all_chunks_direct") == 40
                and all(c.get(k) == 256 for k in ("new", "both_orders", "retain"))
                and c.get("stale") == c.get("rotate") == 0
                and type(c.get("off")) is int and 0 <= c["off"] <= 25)

    checks = {
        "adjoint_9": bool(re.search(r"\bPASS 9 forward/VJP/chunk cases\b", log)),
        "tree_24": (len(tree) == 1 and tree[0]["cases"] == 24
                    and number_ok(tree[0]["max_error"], 1e-9)),
        "training_3x32": (exactly(training, ("seed",), [(s,) for s in SEEDS])
                         and all(r.get("direct") == 32
                                 and all(number_ok(r.get("peak", {}).get(k), 1e-8)
                                         for k in ("loss", "grad", "weight"))
                                 for r in training)),
        "memory_12x256": (exactly(memory, ("seed", "keys", "shuffled"),
                                  [(s, n, f) for s in SEEDS for n in (4, 16)
                                   for f in (False, True)])
                          and all(memory_ok(r) for r in memory)),
        "pointer_chains_12x256": (
            exactly(hops, ("seed", "hops"), [(s, h) for s in SEEDS
                                            for h in (2, 4, 8, 16)])
            and all(r.get("chains") == 256 and r.get("all_steps_correct") is True
                    for r in hops)),
    }
    # Logs do not report the actual chunk-logits error separately; keep it open.
    report = {
        "sha": sha, "checkout_sha_matches": bound, "conclusion": conclusion,
        "cpu_synthetic_checks": checks,
        "cpu_synthetic_counts_pass": bound and completed and all(checks.values()),
        "chunk_last_logits_numeric_evidence": "pending",
        "gpu_execution": "pending",
        "stage_acceptance": "incomplete",
    }
    pilots = [r for r in rows if "delayed_retrieval_pilot" in r]
    if len(pilots) == 1:
        pilot = pilots[0]["delayed_retrieval_pilot"]
        pairs = []
        try:
            for seed in SEEDS:
                a = pilot[str(seed)]["ANC-CIM"]
                b = pilot[str(seed)]["ANC-affine-control"]
                if a["updates"] != b["updates"] or a["ood"]["total"] != b["ood"]["total"]:
                    raise ValueError("unmatched budget")
                pairs.append({"seed": seed, "cim": a["ood"]["correct"],
                              "control": b["ood"]["correct"], "total": a["ood"]["total"]})
            report["matched_retrieval_pilot"] = pairs
            report["candidate_promoted"] = False  # pilot alone is not a promotion contract
        except (KeyError, TypeError, ValueError):
            report["matched_retrieval_pilot"] = "incomplete"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--sha", required=True)
    p.add_argument("--conclusion", required=True, choices=("success", "failure", "in_progress"))
    a = p.parse_args()
    report = audit(a.log.read_text(), a.sha, a.conclusion)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["cpu_synthetic_counts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
