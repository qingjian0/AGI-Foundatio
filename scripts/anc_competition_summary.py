"""Summarize completed ANC corpus competition across seeds."""
import argparse
import json
import statistics
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    args = p.parse_args()
    rows = json.loads(Path(args.results).read_text())
    expected = {(a, s) for a in ("base", "integral", "affine", "stable")
                for s in (17, 29, 43)}
    actual = {(r["architecture"], r["seed"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("incomplete or duplicate competition records")
    for field in ("corpus_sha256", "training_tokens"):
        if len({r[field] for r in rows}) != 1:
            raise ValueError(f"unmatched {field}")
    summary = {}
    for arch in sorted({r["architecture"] for r in rows}):
        group = [r for r in rows if r["architecture"] == arch]
        losses = [r["validation_final_bits_per_byte"] for r in group]
        summary[arch] = {
            "mean_bpb": statistics.mean(losses),
            "stdev_bpb": statistics.stdev(losses),
            "parameters": group[0]["parameters"],
            "mean_bytes_per_second": statistics.mean(
                r["training_bytes_per_second"] for r in group),
        }
    print(json.dumps({"results": summary, "promotion": "not_evaluated",
                      "scope": "matched tokens, not matched parameters"}, indent=2))


if __name__ == "__main__":
    main()
