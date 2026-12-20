"""Select nondominated measured GPU candidates; never infer missing memory."""
import argparse
import json
import math
import sys


def frontier(rows):
    valid = [r for r in rows if all(isinstance(r.get(k), (int,float)) and math.isfinite(r[k]) and r[k]>0 for k in ("seconds","peak_allocated_mib"))]
    return sorted([r for r in valid if not any(
        s["seconds"] <= r["seconds"] and s["peak_allocated_mib"] <= r["peak_allocated_mib"]
        and (s["seconds"] < r["seconds"] or s["peak_allocated_mib"] < r["peak_allocated_mib"])
        for s in valid)],key=lambda r:(r["peak_allocated_mib"],r["seconds"]))

def select(rows,budget):
    return min((r for r in frontier(rows) if r["peak_allocated_mib"]<=budget),key=lambda r:r["seconds"],default=None)

def self_test():
    rows=[{"seconds": 2,"peak_allocated_mib": 4},{"seconds": 1,"peak_allocated_mib": 8},{"seconds": 3,"peak_allocated_mib": 5},{"seconds": .1,"peak_allocated_mib": None}]
    assert len(frontier(rows))==2
    assert select(rows,4)==rows[0]
    assert select(rows,8)==rows[1]
    assert select(rows,3) is None
    assert frontier([rows[-1]])==[]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--budget-mib",type=float,default=float("inf"))
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
        print("PASS")
        return
    rows=[json.loads(line) for line in sys.stdin if line.strip()]
    print(json.dumps({"frontier": frontier(rows),"winner": select(rows,a.budget_mib)}))
if __name__=="__main__":
    main()
