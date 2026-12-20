"""Factor surface-form transfer from update handling; parser is a fixture oracle."""
import argparse
import json
import random
import re
from collections import Counter

import torch
from torch.nn import functional as F

from native_memory_heldout_language import KEYS, encode, example
from native_retrieval_lm import RetrievalLM


def render(writes, key, fact_held, query_held):
    query = f"Current number for {key}:" if query_held else f"What did {key} pick last?"
    if fact_held:
        return "".join(f"{k} stored {v}. " if not revision else
                       f"Revision: {k} now has {v}. "
                       for k, v, revision in writes) + query
    return "".join(f"{k} picks {v}. " if not revision else
                   f"Update {k} to {v}. "
                   for k, v, revision in writes) + query


def oracle(text, fact_held, query_held):
    if fact_held:
        line_pat = r"(?:Revision: ([A-Z][a-z]{2}) now has|([A-Z][a-z]{2}) stored) ([1-8])"
    else:
        line_pat = r"(?:Update ([A-Z][a-z]{2}) to|([A-Z][a-z]{2}) picks) ([1-8])"
    query_pat = (r"Current number for ([A-Z][a-z]{2}):" if query_held else
                 r"What did ([A-Z][a-z]{2}) pick last\?")
    *writes, query = text.split(". ")
    assert len(writes) == 4
    state = {}
    for write in writes:
        revised, initial, value = re.fullmatch(line_pat, write).groups()
        state[revised or initial] = value
    return state[re.fullmatch(query_pat, query)[1]]


def paired(rng, fact_held, query_held, overwrite, pool=KEYS):
    target, untouched, decoy, other = rng.sample(pool, 4)
    old, new, keep, distract = rng.sample("12345678", 4)
    positions = rng.sample(range(3), 2)
    prior, current = sorted(positions)
    remaining = next(i for i in range(3) if i not in positions)
    writes = [None] * 4
    writes[prior] = (target if overwrite else other, old, False)
    writes[current] = (target, new, True)
    writes[remaining] = (untouched, keep, False)
    writes[3] = (decoy, distract, False)
    swap = list(writes)
    swap[prior], swap[current] = ((writes[prior][0], new, False), (target, old, True))
    a, b = render(writes, target, fact_held, query_held), render(swap, target, fact_held, query_held)
    assert a != b and Counter(a) == Counter(b)
    assert sum(k == target for k, _, _ in writes) == (2 if overwrite else 1)
    rows = [(a, new), (b, old), (render(writes, untouched, fact_held, query_held), keep),
            (render(swap, untouched, fact_held, query_held), keep)]
    assert all(oracle(x, fact_held, query_held) == y for x, y in rows)
    return rows, (old, new), current


@torch.inference_mode()
def metric(model, fact_held, query_held, overwrite, mode):
    rng = random.Random(97_333)
    cases = [paired(rng, fact_held, query_held, overwrite) for _ in range(96)]
    x, y = encode([p for group, _, _ in cases for p in group])
    model.enabled = mode != "off"
    handle = None
    if mode == "rotated_values":
        handle = model.v.register_forward_hook(lambda _m, _i, out: out.roll(1, 1))
    try:
        logits = torch.cat([model(z)[:, -1] for z in x.split(16)])
    finally:
        if handle is not None:
            handle.remove()
    pred = logits.argmax(-1).reshape(-1, 4)
    restricted = (logits[:, ord("1"):ord("8")+1].argmax(-1) + ord("1")).reshape(-1, 4)
    restricted_target = restricted.eq(y.reshape(-1, 4))
    hits = pred.eq(y.reshape(-1, 4))
    swapped = torch.tensor([[ord(a), ord(b)] for _, (a, b), _ in cases])
    opposite = int(pred[:, :2].eq(swapped).sum())
    return dict(maps=len(cases), target_both=int(hits[:, :2].all(1).sum()),
                untouched_both=int(hits[:, 2:].all(1).sum()), joint_all=int(hits.all(1).sum()),
                stale=opposite if overwrite else None,
                restricted_target_both=int(restricted_target[:, :2].all(1).sum()),
                restricted_joint=int(restricted_target.all(1).sum()),
                restricted_uniform_independent_pair_chance=1/64,
                restricted_uniform_independent_joint_chance=1/4096,
                swapped_alternative=None if overwrite else opposite,
                valid_digit=int(((pred >= ord("1")) & (pred <= ord("8"))).sum()),
                target_positions=dict(Counter(pos for _, _, pos in cases)),
                fixture_oracle_exact=4 * len(cases))


TRAIN_QUESTIONS = (
    "What did {key} pick last?",
    "What did {key} get today?",
    "What does {key} hold now?",
    "Give the number for {key}",
)


def styled(example_text, answer, style):
    match = re.search(r"What did ([A-Z][a-z]{2}) pick last\?$", example_text)
    assert match
    question = TRAIN_QUESTIONS[style].format(key=match[1])
    assert len(question) == len(match[0])
    return example_text[:match.start()] + question, answer


# Same length and same character inventory; these spellings never train.
NEW_KEYS = ("Aen", "Bea", "Eia", "Iva", "Lio", "Moe", "Nae", "Zia")
assert not set(NEW_KEYS) & set(KEYS)
assert set("".join(NEW_KEYS)) <= set("".join(KEYS))


@torch.inference_mode()
def intervene(model, fact_held, query_held, pool):
    rng = random.Random(97_333)
    cases = [paired(rng, fact_held, query_held, True, pool) for _ in range(96)]
    examples = [row for group, _, _ in cases for row in group]
    x, y = encode(examples)
    masks = {"target": [], "unrelated": []}
    alternatives = []
    missed = 0
    for group, (old, new), _ in cases:
        record_masks = []
        for txt, _ in group:
            records = list(re.finditer(r"[^.]+[.] ", txt))
            if len(records) != 4 or any(len(re.findall(r"[1-8]", m[0])) != 1 for m in records):
                missed += 1
                continue
            target = [m.span() for m in records if re.search(r"[1-8]", m[0])[0] in (old, new)]
            other = [m.span() for m in records if re.search(r"[1-8]", m[0])[0] not in (old, new)]
            record_masks.append((target, other))
        if len(record_masks) != 4:
            continue
        for i, (target, other) in enumerate(record_masks):
            mate = record_masks[i ^ 1]
            assert target == mate[0] and other == mate[1]
            assert len(target) == len(other) == 2
            txt, answer = group[i]
            donor, donor_answer = group[i ^ 1]
            assert all(txt[a:b] == donor[a:b] for a, b in other)
            assert all(txt[a:b] != donor[a:b] for a, b in target)
            assert (answer != donor_answer) == (i < 2)
            for mode, spans in (("target", target), ("unrelated", other)):
                mask = torch.zeros(x.size(1), dtype=torch.bool)
                for left, right in spans:
                    mask[left:right] = True
                masks[mode].append(mask)
        alternatives += [ord(old), ord(new)]
    if missed:
        return {"maps": len(cases), "missed_parse": missed}
    masks = {key: torch.stack(value) for key, value in masks.items()}
    alt = torch.tensor(alternatives).reshape(-1, 2)
    y = y.reshape(-1, 4)
    preds = {}
    logits_by_mode = {}
    for mode in ("aligned", "null", "off", "target", "unrelated"):
        model.enabled = mode != "off"
        chunks = []
        for start in range(0, len(x), 16):
            batch = x[start:start + 16]
            assert start % 4 == 0 and len(batch) % 4 == 0
            hook = None
            if mode in masks or mode == "null":
                mask = masks[mode if mode != "null" else "target"][start:start + len(batch)]
                ids = torch.arange(len(batch))
                donor_ids = ids if mode == "null" else ids ^ 1
                def transplant(_module, _inputs, value):
                    return torch.where(mask.unsqueeze(-1), value[donor_ids], value)
                hook = model.v.register_forward_hook(transplant)
            try:
                chunks.append(model(batch)[:, -1])
            finally:
                if hook is not None:
                    hook.remove()
        logits_by_mode[mode] = torch.cat(chunks)
        preds[mode] = logits_by_mode[mode].argmax(-1).reshape(-1, 4)
    assert torch.equal(logits_by_mode["null"], logits_by_mode["aligned"])
    baseline_correct = preds["aligned"][:, :2].eq(y[:, :2])
    result = {"maps": len(cases), "missed_parse": 0,
              "eligible_baseline_target_responses": int(baseline_correct.sum()),
              "null_logits_identical": True,
              "patched_positions_mean": {k: float(v.sum(-1).float().mean()) for k, v in masks.items()},
              "mean_logit_change": {k: float((logits_by_mode[k] - logits_by_mode["aligned"]).abs().mean())
                                    for k in ("target", "unrelated", "null")}}
    for mode, pred in preds.items():
        h = pred.eq(y)
        follow = pred[:, :2].eq(alt)
        result[mode] = dict(target_both=int(h[:, :2].all(1).sum()),
                            retained_both=int(h[:, 2:].all(1).sum()),
                            joint_all=int(h.all(1).sum()),
                            follows_stale=int(follow.sum()),
                            follows_stale_given_baseline_correct=int((follow & baseline_correct).sum()),
                            valid_digits=int(((pred >= ord("1")) & (pred <= ord("8"))).sum()))
    result["target_minus_unrelated_conditional_follow"] = (
        result["target"]["follows_stale_given_baseline_correct"] -
        result["unrelated"]["follows_stale_given_baseline_correct"])
    return result


def layout_group(rows, layout_index):
    # Fixed previous layout A B A* D versus uniform among the three orders
    # where original A precedes update A* and decoy D remains last.
    # Same slots on all four responses in each counterfactual group.
    order = ((0, 1, 2, 3), (0, 2, 1, 3), (1, 0, 2, 3))[layout_index]
    out = []
    for txt, answer in rows:
        *facts, query = txt.split(". ")
        assert len(facts) == 4
        changed = ". ".join([*(facts[i] for i in order), query])
        assert len(txt) == len(changed) and Counter(txt) == Counter(changed)
        assert oracle(changed, False, False) == answer
        out.append((changed, answer))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=200)
    args = p.parse_args()
    torch.set_num_threads(1)
    for randomized in (True,):
        for enabled in (True,):
            torch.manual_seed(args.seed)
            model = RetrievalLM(enabled)
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            rng = random.Random(args.seed + 321)
            layout_rng = random.Random(args.seed + 7333)
            layouts = Counter()
            model.train()
            predictions = 0
            for step in range(args.steps):
                rows = []
                for _ in range(2):
                    latents = example(rng)[0]
                    index = layout_rng.randrange(3) if randomized else 0
                    rows.extend(layout_group(latents, index))
                    layouts[index] += 1
                x, y = encode([styled(*entry, (step + i // 4) % 4)
                               for i, entry in enumerate(rows)])
                logits = model(x)[:, -1]
                loss = F.cross_entropy(logits, y)
                pair_logits = logits.reshape(-1, 4, logits.size(-1))[:, :2]
                pair_ids = y.reshape(-1, 4)[:, :2]
                assert (pair_ids[:, 0] != pair_ids[:, 1]).all()
                own = pair_logits.gather(-1, pair_ids.unsqueeze(-1)).squeeze(-1)
                swapped = pair_logits.gather(-1, pair_ids.flip(1).unsqueeze(-1)).squeeze(-1)
                loss = loss + F.softplus(1. - (own - swapped)).mean()
                predictions += y.numel()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            model.eval()
            result = {f"entity_{label}_surface_{int(held)}":
                      intervene(model, held, held, pool)
                      for held in (False, True)
                      for label, pool in (("seen", KEYS), ("novel", NEW_KEYS))}
            print(json.dumps(dict(seed=args.seed, steps=args.steps, randomized_layout=randomized,
                                  layout_histogram=dict(layouts), predictions=predictions,
                                  trained_retrieval=enabled,
                                  parameters=sum(p.numel() for p in model.parameters()),
                                  results=result)), flush=True)


if __name__ == "__main__":
    main()
