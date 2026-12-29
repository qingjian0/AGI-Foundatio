"""Two timed doors on a 9-cell corridor. Run with Python 3.11, no dependencies."""
import json
from collections import Counter
from itertools import product

SCHEDULES = [(p, a) for p in range(2, 8) for a in range(p)]
DOORS = (2, 6)


def opens(schedule, arrival):
    period, phase = schedule
    return arrival % period == phase


def run(pair, mode):
    truth = dict(zip(DOORS, pair, strict=True))
    candidates = {x: list(SCHEDULES) for x in DOORS}
    if mode == "period":
        candidates = {x: [s for s in SCHEDULES if s[0] == truth[x][0]] for x in DOORS}
    if mode == "oracle":
        candidates = {x: [truth[x]] for x in DOORS}
    counts = Counter()
    pos = tick = 0
    for leg in range(8):
        goal = 8 if leg % 2 == 0 else 0
        while pos != goal:
            tick += 1
            dest = pos + (1 if goal > pos else -1)
            if dest in candidates:
                hypotheses = candidates[dest]
                if mode != "blind" and not any(opens(s, tick) for s in hypotheses):
                    counts["wait"] += 1
                    continue
                passed = opens(truth[dest], tick)
                if mode != "blind":
                    candidates[dest] = [s for s in hypotheses if opens(s, tick) == passed]
                    if not candidates[dest]:
                        raise ValueError("schedule outside hypothesis set")
                if not passed:
                    counts["collision"] += 1
                    counts["early" if leg < 4 else "late"] += 1
                    continue
            pos = dest
    counts["ticks"] = tick
    counts["cost"] = tick + 2 * counts["collision"]
    counts["identified"] = sum(len(h) == 1 for h in candidates.values())
    return counts


def main():
    for mode in ("blind", "infer", "period", "oracle"):
        total = Counter()
        for pair in product(SCHEDULES, repeat=2):
            total.update(run(pair, mode))
        print(mode, json.dumps(total, sort_keys=True))


if __name__ == "__main__":
    main()
