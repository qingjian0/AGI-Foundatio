"""Summarize measured end-to-end training results without extrapolation."""
import argparse
import json
import math
from collections import defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    a = p.parse_args()
    groups = defaultdict(list)
    with open(a.input) as f:
        for line in f:
            row = json.loads(line)
            if row.get("parity") is not True:
                raise ValueError("uncertified result")
            if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
                raise ValueError("invalid measurement")
            groups[(row["device"],row["parameters"],row["length"])].append(row)
    if not groups:
        raise ValueError("no benchmark data")
    for (device,params,length),rows in sorted(groups.items()):
        refs = [r for r in rows if r["backend"] == "serial"]
        if len(refs) != 1:
            raise ValueError("expected exactly one serial reference")
        best = min(rows,key=lambda r:r["seconds"])
        print(json.dumps({"device":device,"parameters":params,"length":length,
            "selected_backend":best["backend"],"block":best["block"],
            "speedup":refs[0]["seconds"]/best["seconds"],
            "tokens_per_second":best["tokens_per_second"],
            "candidates":[{"backend":r["backend"],"block":r["block"],
                "speedup":refs[0]["seconds"]/r["seconds"]} for r in rows]}))

if __name__ == "__main__":
    main()
