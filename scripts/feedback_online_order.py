"""Online ordering under changes in the shifted counterexample stream."""
import random
from collections import deque
from itertools import product
from statistics import mean

BASE = list(product(range(11), repeat=2))
# Reuse the six distinct public hits of the previous unshifted suite.
CACHE = {(k, k) for k in range(2, 8)}
PRIOR = sorted(BASE, key=lambda pair: pair not in CACHE)
RANK_GAIN = {p: BASE.index(p) - PRIOR.index(p) for p in BASE}


def streams(seed):
    rng = random.Random(seed)
    familiar = [(k, 0) for k in range(2, 8)] * 3
    shifted = list(product(range(2, 8), range(1, 4)))
    rng.shuffle(familiar)
    rng.shuffle(shifted)
    recovery = familiar.copy()
    rng.shuffle(recovery)
    mixed = familiar + shifted + recovery
    rng.shuffle(mixed)
    return {"blocks": familiar + shifted + recovery, "mixed": mixed,
            "alternating": [t for pair in zip(familiar, shifted, strict=True) for t in pair],
            "shifted": shifted}


def replay(stream, policy):
    gains = deque(maxlen=4)
    by_shift = {}
    costs = []
    for k, shift in stream:
        use = {"context": by_shift.get(shift, 1) > 0, "base": False, "prior": True,
               "recent": not gains or gains[-1] > 0,
               "window": not gains or sum(gains) > 0}[policy]
        order = PRIOR if use else BASE
        for n, (x, y) in enumerate(order, 1):
            if x+y >= 2*k+shift and max(x, y-shift) < k+1:
                break
        else:
            raise ValueError("No public hit")
        if (x, y) != (k, k+shift):
            raise ValueError("Wrong counterexample")
        # Unique hit makes both ranks known without additional queries.
        gains.append(RANK_GAIN[x, y])
        by_shift[shift] = by_shift.get(shift, 0) + gains[-1]
        costs.append(n)
    return costs


def main():
    for name in streams(0):
        for policy in ("base", "prior", "recent", "window", "context"):
            runs = [replay(streams(seed)[name], policy) for seed in range(100)]
            totals = list(map(sum, runs))
            phases = [mean(sum(r[i:i+18]) for r in runs)
                      for i in range(0, len(runs[0]), 18)] if name == "blocks" else []
            print(name, policy, mean(totals), min(totals), max(totals), phases)


if __name__ == "__main__":
    main()
