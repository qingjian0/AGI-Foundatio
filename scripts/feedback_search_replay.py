"""Replay first answers from Actions 51625929025 on feedback_balanced v1."""
import json
from collections import Counter
from hashlib import sha256

import feedback_balanced as suite
import feedback_pilot as pilot

FIRST = {
  "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca": [
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<",
    "0 10",
    "0 10",
    "0 10",
    "0 10",
    "0 10",
    "0 10",
    "0 1",
    "0 10",
    "0 10",
    "0 10",
    "0 10",
    "0 10",
    "0 1",
    "0 3",
    "0 10",
    "0 10",
    "2 3",
    "2 10"
  ],
  "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e": [
    "<=",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<=",
    "<",
    "<",
    "<",
    "<",
    "<",
    "<=",
    "<=",
    "<=",
    "<=",
    "<=",
    "<=",
    "3 1",
    "3 2",
    "3 5",
    "3 7",
    "3 9",
    "3 5",
    "3 2",
    "4 3",
    "4 4",
    "4 6",
    "4 8",
    "4 10",
    "3 1",
    "3 3",
    "3 3",
    "3 7",
    "3 3",
    "3 7"
  ]
}


def solve(task, order):
    return suite.search(order, lambda x: pilot.feedback(task, x) in
                        ("公开样例全部通过", "公开检查通过"), len(order))


def main():
    tasks = list(suite.tasks())
    digest = sha256(json.dumps([suite.prompt(t) for t in tasks]).encode()).hexdigest()
    if digest != "ac3ee0a23616d9eac53cb7efc561e8528fa8711eecec9338d8d0026ccb697b45":
        raise ValueError("Archived predictions require the original prompt order")
    # Separate cold-start cost. Only use public hits from other families.
    archive = [solve(t, pilot.choices(t)) for t in tasks]
    print("archive construction calls", sum(n for _, n in archive))
    # Shift one variable to break the shared x=y shortcut.
    freq = Counter(hit for t, (hit, _) in zip(tasks, archive, strict=True)
                   if t[0] == "math")
    for method in ("original", "diagonal", "other_family"):
        order = pilot.choices(("math", "upper", 2))
        if method == "diagonal":
            order.sort(key=lambda x: len(set(x.split())))
        if method == "other_family":
            order.sort(key=lambda x: -freq[x])
        counts = []
        for shift in (1, 2, 3):
            for k in range(2, 8):
                # Refute x+y >= 2k+s implies max(x,y-s) >= k+1.
                def check(value, k=k, shift=shift):
                    x, y = map(int, value.split())
                    return x+y >= 2*k+shift and max(x, y-shift) < k+1

                answer, n = suite.search(order, check, len(order))
                if answer != f"{k} {k+shift}":
                    raise ValueError("Unexpected shifted result")
                counts.append(n)
        print("shifted", method, sum(counts), "calls for", len(counts))
    for strategy in ["original", *FIRST, "diagonal", "other_family"]:
        results = []
        for i, task in enumerate(tasks):
            order = pilot.choices(task)
            if strategy in FIRST:
                first = FIRST[strategy][i].strip()
                order.remove(first)
                order.insert(0, first)
            elif strategy == "diagonal" and task[0] == "math":
                order.sort(key=lambda x: len(set(x.split())))
            elif strategy == "other_family":
                freq = Counter(hit for t, (hit, _) in zip(tasks, archive, strict=True)
                               if t[0] == task[0] and t[1] != task[1])
                order.sort(key=lambda x: -freq[x])
            answer, calls = solve(task, order)
            results.append((task[0], calls, pilot.grade(task, answer) == "pass"))
        print(strategy, {d: sum(n for domain, n, _ in results if domain == d)
                         for d in ("code", "math")},
              "correct by budget", {b: sum(ok and n <= b for _, n, ok in results)
                                    for b in (1, 6, 12, 121)})


if __name__ == "__main__":
    main()
