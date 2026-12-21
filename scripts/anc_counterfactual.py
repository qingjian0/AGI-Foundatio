"""Counterfactual retrieval examples with variable templates and shared value prefixes."""
import random


def counterfactual_pairs(seed, count):
    rng = random.Random(seed)
    templates = (
        "Records [{facts}]\nFind {key}.",
        "Lookup {key} in the following entries:\n{facts}",
        "{facts}\nReturn the value associated with {key}.",
    )
    for i in range(count):
        keys = [f"id{n:04d}" for n in rng.sample(range(10000), 6)]
        prefix = f"{rng.randrange(1000):03d}"
        values = [prefix + f"{n:04d}" for n in rng.sample(range(10000), 6)]
        a, b = rng.sample(range(6), 2)
        template = templates[i % len(templates)]

        def render(vals, key, keys=keys, template=template):
            facts = " | ".join(f"{k}:{v}" for k, v in zip(keys, vals))
            return template.format(facts=facts, key=key)

        swapped = values.copy()
        swapped[a], swapped[b] = swapped[b], swapped[a]
        yield (render(values, keys[a]), values[a],
               render(swapped, keys[a]), swapped[a],
               render(values, keys[b]), values[b])


def score_pairs(pairs, predict):
    total = correct = 0
    for prompt, target, swapped, new_target, other, other_target in pairs:
        outputs = [predict(p) for p in (prompt, swapped, other)]
        correct += int(outputs == [target, new_target, other_target])
        total += 1
    return {"pairs_correct": correct, "pairs_total": total}


if __name__ == "__main__":
    import json

    for seed in (17, 29, 43):
        pairs = list(counterfactual_pairs(seed, 1024))
        print(json.dumps({"seed": seed, "constant": score_pairs(pairs, lambda p: "")}))
