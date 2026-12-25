"""Balanced development suite and a separate multi-query tool baseline."""
import argparse
import json
import time
from pathlib import Path

import feedback_pilot as pilot


def tasks():
    for kind in ("first", "last", "count"):
        for target in pilot.OPS:
            yield "code", kind, target
    for kind in ("upper", "lower", "product"):
        for k in range(2, 8):
            yield "math", kind, k


def prompt(task):
    domain, kind, target = task
    if domain == "math":
        return pilot.prompt(task)
    relation = {"<": "小于", ">": "大于", "<=": "小于或等于",
                ">=": "大于或等于", "==": "等于", "!=": "不等于"}[target]
    return (f"匹配条件是元素 v {relation}阈值 t。请补全整数列表 a 的程序。"
            "只输出一个比较符 < <= > >= == != 。\n"
            "hits = [i for i, v in enumerate(a) if v __ t]\n"
            f"return {pilot.body(kind)}")


def search(candidates, check, budget):
    for count, candidate in enumerate(candidates[:budget], 1):
        if check(candidate):
            return candidate, count
    return "", min(budget, len(candidates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=121)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("positive budget required")
    rows = []
    with args.out.open("x", encoding="utf-8") as stream:
        for task in tasks():
            start = time.perf_counter()
            candidates = pilot.choices(task)
            answer, calls = search(
                candidates,
                lambda candidate, task=task: pilot.feedback(task, candidate) in
                ("公开样例全部通过", "公开检查通过"),
                args.budget,
            )
            seconds = time.perf_counter() - start
            result = pilot.grade(task, answer) if answer else "abstain"
            row = {"mode": "public_search", "task": task, "prompt": prompt(task),
                       "answer": answer, "calls": calls, "seconds": seconds,
                       "budget": args.budget, "result": result}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=stream)
    for domain in ("code", "math"):
        group = [r for r in rows if r["task"][0] == domain]
        print(domain, "correct", sum(r["result"] == "pass" for r in group),
              "of", len(group), "public calls", sum(r["calls"] for r in group))


if __name__ == "__main__":
    main()
