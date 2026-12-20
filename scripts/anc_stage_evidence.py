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
    # Include exact scalar types: True and 1 (and 1.0) compare equal in Python.
    def typed(values):
        return tuple((type(value), value) for value in values)

    actual = [tuple(row.get(key) for key in keys) for row in rows]
    if any(type(value) not in (bool, int) for row in actual for value in row):
        return False
    return len(actual) == len(expected) and {typed(r) for r in actual} == {typed(r) for r in expected}


def number_ok(value, limit):
    # Check the bound before converting a potentially enormous int to float.
    return type(value) in (float, int) and 0 <= value <= limit and math.isfinite(value)


def count_is(value, expected):
    return type(value) is int and value == expected


def count_in_range(value, low, high):
    return type(value) is int and low <= value <= high


def positive_count(value):
    return type(value) is int and value > 0


def checkout_matches(log, sha):
    # A fetch alone can name a different commit from the actually checked-out
    # tree. Require the full HEAD printed by actions/checkout after checkout.
    lines = [re.sub(r"^\d{4}-\d\d-\d\dT\S+Z\s+", "", line).strip()
             for line in log.splitlines()]
    fetches = [line for line in lines if re.match(r"^\[command\]/usr/bin/git .*\bfetch\b", line)]
    heads = [lines[i + 1] for i, line in enumerate(lines[:-1])
             if line == "[command]/usr/bin/git log -1 --format=%H"]
    return (heads == [sha]
            and any(re.search(r"\+" + sha + r":refs/", line) for line in fetches))


def audit(log, sha, conclusion):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("require exact 40-character SHA")
    bound = checkout_matches(log, sha)
    completed = conclusion == "success"
    rows = records(log)
    tree = [r for r in rows if "cases" in r and "max_error" in r]
    training = [r for r in rows if "seed" in r and "peak" in r and "direct" in r]
    memory = [r for r in rows if "shuffled" in r and "counts" in r]
    hops = [r for r in rows if "hops" in r and "chains" in r]
    def memory_ok(row):
        c = row.get("counts", {})
        return (isinstance(c, dict) and count_is(row.get("maps"), 256)
                and count_is(row.get("train_direct"), 80)
                and count_is(row.get("all_chunks_direct"), 40)
                and all(count_is(c.get(k), 256) for k in ("new", "both_orders", "retain"))
                and all(count_is(c.get(k), 0) for k in ("stale", "rotate"))
                and count_in_range(c.get("off"), 0, 25))

    def training_ok(row):
        peak = row.get("peak")
        return (count_is(row.get("direct"), 32) and isinstance(peak, dict)
                and all(number_ok(peak.get(k), 1e-8) for k in ("loss", "grad", "weight")))

    checks = {
        "adjoint_9": bool(re.search(r"\bPASS 9 forward/VJP/chunk cases\b", log)),
        "tree_24": (len(tree) == 1 and count_is(tree[0]["cases"], 24)
                    and number_ok(tree[0]["max_error"], 1e-9)),
        "training_3x32": (exactly(training, ("seed",), [(s,) for s in SEEDS])
                         and all(training_ok(r) for r in training)),
        "memory_12x256": (exactly(memory, ("seed", "keys", "shuffled"),
                                  [(s, n, f) for s in SEEDS for n in (4, 16)
                                   for f in (False, True)])
                          and all(memory_ok(r) for r in memory)),
        "pointer_chains_12x256": (
            exactly(hops, ("seed", "hops"), [(s, h) for s in SEEDS
                                            for h in (2, 4, 8, 16)])
            and all(count_is(r.get("chains"), 256) and r.get("all_steps_correct") is True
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
                total = a["ood"]["total"]
                if not (positive_count(a["updates"])
                        and count_is(b["updates"], a["updates"])
                        and positive_count(total) and count_is(b["ood"]["total"], total)
                        and all(count_in_range(x["ood"]["correct"], 0, total) for x in (a, b))):
                    raise ValueError("invalid or unmatched budget")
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
