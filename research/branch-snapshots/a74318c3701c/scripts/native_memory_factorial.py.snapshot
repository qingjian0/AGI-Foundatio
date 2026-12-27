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


def identity_diagnostic(model, batch):
    # Targets derived from raw fixture text; used only as train supervision
    # or evaluation instrumentation, never as an input or address mask.
    query_grams = batch[:, -23:].unfold(1, 3, 1)
    pos = (query_grams[:, :, None] == model.address_names[:, None]).all(-1).any(1)
    assert pos.any(1).all() and (~pos).any(1).all()
    scores = model.address_scores
    match = scores.masked_fill(~pos,float("-inf"))
    wrong = scores.masked_fill(pos,float("-inf"))
    loss = (scores.logsumexp(1) - match.logsumexp(1)).mean()
    margin = match.max(1).values - wrong.max(1).values
    return loss, pos.gather(1, scores.argmax(1, keepdim=True)).sum(), margin.sum()


@torch.inference_mode()
def metric(model, fact_held, query_held, overwrite, mode, pool=KEYS):
    rng = random.Random(97_333)
    cases = [paired(rng, fact_held, query_held, overwrite, pool) for _ in range(96)]
    x, y = encode([p for group, _, _ in cases for p in group])
    model.enabled = mode != "off"
    model.erase_off = mode == "erase_off"
    model.routing_mode = mode
    handle = None
    if mode == "rotated_values":
        handle = model.v.register_forward_hook(lambda _m, _i, out: out.roll(1, 1))
    route_hits, route_margin = 0, 0.
    try:
        pieces = []
        for z in x.split(16):
            pieces.append(model(z)[:, -1])
            if model.address_scores is not None:
                _, hits_at_address, margin = identity_diagnostic(model, z)
                route_hits += int(hits_at_address)
                route_margin += float(margin)
        logits = torch.cat(pieces)
    finally:
        if handle is not None:
            handle.remove()
    pred = logits.argmax(-1).reshape(-1, 4)
    restricted = (logits[:, ord("1"):ord("8")+1].argmax(-1) + ord("1")).reshape(-1, 4)
    restricted_target = restricted.eq(y.reshape(-1, 4))
    hits = pred.eq(y.reshape(-1, 4))
    swapped = torch.tensor([[ord(a), ord(b)] for _, (a, b), _ in cases])
    opposite = int(pred[:, :2].eq(swapped).sum())
    return dict(maps=len(cases), address_hits=route_hits if mode != 'off' else None,
                address_margin_total=route_margin if mode != 'off' else None,
                target_both=int(hits[:, :2].all(1).sum()),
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


def forced_logits(model, x, positions, mode):
    h = model.emb(x)
    for block in model.blocks:
        h, _ = block(h)
    q = F.normalize(model.q(h), dim=-1)
    k = F.normalize(model.k(h), dim=-1)
    scores = (q @ k.transpose(-1, -2) * 16)[:, -1]
    indices = {name: torch.stack((pos, pos + 1), dim=1)
               for name, pos in positions.items()}
    weights = scores.softmax(-1)
    clean_mass = {name: weights.gather(1, ix).sum(1) for name, ix in indices.items()}
    if mode in indices:
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices[mode], True)
        weights = scores.masked_fill(~keep, float("-inf")).softmax(-1)
    value = (weights.unsqueeze(1) @ model.v(h))[:, 0]
    last = h[:, -1]
    last = last + float(mode != "off") * model.gate(last).sigmoid() * value
    return model.norm(last) @ model.emb.weight.T, clean_mass


@torch.inference_mode()
def intervene(model, fact_held, query_held, pool):
    rng = random.Random(97_333)
    cases = [paired(rng, fact_held, query_held, True, pool) for _ in range(96)]
    x, y = encode([row for group, _, _ in cases for row in group])
    modes = ("current", "stale", "unrelated")
    positions, expected = ({m: [] for m in modes} for _ in range(2))
    for group, (old, new), _ in cases:
        distract = next(v for v in "12345678" if v not in (old, new, group[2][1])
                        and v in group[0][0])
        for i, (txt, answer) in enumerate(group):
            locs = {match[0]: match.start() for match in re.finditer(r"[1-8]", txt)}
            assert len(locs) == 4
            # Untouched queries retain identical target forcing in the current
            # and stale modes; the unrelated mode routes to the late distractor.
            values = (answer, (old, new)[i] if i < 2 else answer, distract)
            assert locs[distract] == max(locs.values())
            for m, v in zip(modes, values):
                pos = locs[v]
                assert txt[pos + 1] == "."
                positions[m].append(pos)
                expected[m].append(ord(v))
    positions = {k: torch.tensor(v) for k, v in positions.items()}
    expected = {k: torch.tensor(v).reshape(-1, 4) for k, v in expected.items()}
    y = y.reshape(-1, 4)
    all_modes = ("clean", "off", *modes)
    preds = {}
    probabilities = {}
    mass_sums = {}
    for mode in all_modes:
        pp, logits = [], []
        for start in range(0, len(x), 16):
            chunk = x[start:start+16]
            logit, mass = forced_logits(model, chunk,
                                       {k: v[start:start+16] for k, v in positions.items()}, mode)
            pp.append(logit.argmax(-1)); logits.append(logit)
            if mode == "clean":
                torch.testing.assert_close(logit, model(chunk)[:, -1], atol=1e-4, rtol=1e-4)
                for k, v in mass.items():
                    mass_sums[k] = mass_sums.get(k, 0.) + float(v.sum())
        preds[mode] = torch.cat(pp).reshape(-1, 4)
        probabilities[mode] = torch.cat(logits).softmax(-1).reshape(96, 4, -1)
    eligible = preds["clean"][:, :2].eq(y[:, :2])
    result = {"maps": len(cases), "window": 2, "clean_native_equivalence": True,
              "eligible_clean_correct_target": int(eligible.sum()),
              "mean_clean_attention_mass": {k: v/len(x) for k,v in mass_sums.items()}}
    for mode in all_modes:
        pred = preds[mode]
        h = pred.eq(y)
        slot = expected.get(mode, expected["current"])
        follow = pred.eq(slot)
        result[mode] = dict(target_both=int(h[:, :2].all(1).sum()),
                            retained_both=int(h[:, 2:].all(1).sum()),
                            joint_all=int(h.all(1).sum()),
                            target_follow=int(follow[:, :2].sum()),
                            target_follow_given_clean_correct=int((follow[:, :2] & eligible).sum()),
                            mean_selected_digit_probability=float(probabilities[mode].gather(
                                -1, slot.unsqueeze(-1))[:, :2].mean()))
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


def delta_write(state, write_key, erase_query, value, strength, erase_off=False):
    """One differentiable recurrent write, with no dependency on query labels."""
    prediction = (erase_query.unsqueeze(1) @ state)[:, 0]
    delta = value if erase_off else value - prediction
    return state + strength * write_key[:, :, None] * delta[:, None, :]


def sequential_write(state, write_key, erase_query, value, strength, alpha):
    erase_prediction = (erase_query.unsqueeze(1) @ state)[:, 0]
    erased = state - alpha * erase_query[:, :, None] * erase_prediction[:, None, :]
    return delta_write(erased, write_key, write_key, value, strength)


class QuerySeparatedLM(RetrievalLM):
    """Fact access only through byte states or causally computed record-end states."""
    def __init__(self, record_slots, erase_alpha):
        super().__init__(True)
        self.record_slots = record_slots
        self.entity_keys = True
        self.erase_alpha = erase_alpha
        self.erase_off = False
        self.routing_mode = 'aligned'
        self.erase_transform = torch.nn.Parameter(torch.eye(32))
        self.recency = torch.nn.Parameter(torch.zeros(()))

    def hidden(self, tokens):
        states = self.emb(tokens)
        for block in self.blocks:
            states, _ = block(states)
        return states

    def forward(self, tokens):
        # Every authored question template in this diagnostic is 23 bytes.
        # The split is a fixture boundary, not a learned parser.
        assert tokens.size(1) > 23
        query = self.hidden(tokens[:, -23:])[:, -1]
        if not self.enabled:
            self.address_scores = None
            return (self.norm(query) @ self.emb.weight.T)[:, None, :]
        prefix = self.hidden(tokens)
        history = prefix[:, :-23]
        if self.record_slots:
            ends = tokens[:, :-23].eq(ord('.'))
            if not torch.all(ends.sum(1) == 4):
                raise ValueError('Expected four input record delimiters')
            history = history[ends].reshape(tokens.size(0), 4, history.size(-1))
        q = F.normalize(self.q(query), dim=-1)
        key_input = history
        if self.entity_keys:
            # Fixture exposes every record entity span, independent of query
            # and gold label; slots are aligned simply by record order.
            chars = tokens[:, :-23].unfold(1, 4, 1)
            upper = (chars[:, :, 0] >= ord("A")) & (chars[:, :, 0] <= ord("Z"))
            lower = ((chars[:, :, 1:3] >= ord("a")) & (chars[:, :, 1:3] <= ord("z"))).all(2)
            spans = upper & lower & chars[:, :, 3].eq(ord(" "))
            assert (spans.sum(1) == 4).all()
            starts = chars[:, :, :3][spans].reshape(tokens.size(0) * 4, 3)
            key_input = self.hidden(starts)[:, -1].reshape_as(history)
        k = F.normalize(self.k(key_input), dim=-1)
        # The four causal records update persistent state in input order.
        # Each new record writes a residual and erases the prediction retrieved
        # along its address. Read receives the resulting state only.
        transformed = F.normalize(k @ self.erase_transform, dim=-1)
        write_keys = transformed
        self.address_scores = (q[:, None] * write_keys).sum(-1) * 16
        self.address_names = starts.reshape(tokens.size(0), 4, 3)
        values = self.v(history)
        state = values.new_zeros(tokens.size(0), values.size(-1), values.size(-1))
        for i in range(4):
            erase_query = k[:, i]
            strength = torch.sigmoid(self.recency * (i - 1.5))
            state = sequential_write(state, write_keys[:, i], erase_query, values[:, i],
                                     strength, 0. if self.erase_off else self.erase_alpha)
        if self.routing_mode in ("oracle_key", "oracle_local_value"):
            assert not self.training
            # Input-based oracle identifies all matching literal record names
            # and selects the final occurrence, independent of the answer digit.
            grams = tokens[:, -23:].unfold(1, 3, 1)
            matches = (grams[:, :, None] == self.address_names[:, None]).all(-1).any(1)
            assert matches.any(1).all()
            idx = (matches * torch.arange(1, 5, device=tokens.device)).argmax(1)
            rows = torch.arange(tokens.size(0), device=tokens.device)
            if self.routing_mode == "oracle_key":
                # Same accumulated recurrent state; swap only read address.
                q = write_keys[rows, idx]
                retrieved = (q.unsqueeze(1) @ state)[:, 0]
            else:
                # Bypass accumulated state, retain learned selected record value.
                retrieved = values[rows, idx]
        else:
            retrieved = (q.unsqueeze(1) @ state)[:, 0]
        final = query + self.gate(query).sigmoid() * retrieved
        # Only the final prediction is used in this benchmark.
        return (self.norm(final) @ self.emb.weight.T)[:, None, :]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=200)
    args = p.parse_args()
    torch.set_num_threads(1)
    for randomized in (True,):
        for alignment_weight in (0., .25):
            torch.manual_seed(args.seed)
            model = QuerySeparatedLM(True, .5)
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
                identity_loss = identity_diagnostic(model, x)[0]
                assert identity_loss.requires_grad
                loss = F.cross_entropy(logits, y) + alignment_weight * identity_loss
                pair_logits = logits.reshape(-1, 4, logits.size(-1))[:, :2]
                pair_ids = y.reshape(-1, 4)[:, :2]
                assert (pair_ids[:, 0] != pair_ids[:, 1]).all()
                own = pair_logits.gather(-1, pair_ids.unsqueeze(-1)).squeeze(-1)
                swapped = pair_logits.gather(-1, pair_ids.flip(1).unsqueeze(-1)).squeeze(-1)
                updated_contrast = F.softplus(1. - (own - swapped)).mean()
                if True:
                    unchanged_logits = logits.reshape(-1, 4, logits.size(-1))[:, 2:]
                    unchanged_ids = y.reshape(-1, 4)[:, 2:]
                    assert torch.equal(unchanged_ids[:, 0], unchanged_ids[:, 1])
                    assert (unchanged_ids != pair_ids).all()
                    unchanged_own = unchanged_logits.gather(-1, unchanged_ids.unsqueeze(-1))
                    # Same target labels already used by CE are wrong alternatives
                    # for the unchanged key; use the same two for both twins.
                    negatives = unchanged_logits.gather(
                        -1, pair_ids[:, None, :].expand(-1, 2, -1))
                    unchanged_contrast = F.softplus(1. - (unchanged_own - negatives)).mean()
                    loss = loss + .5 * (updated_contrast + unchanged_contrast)
                else:
                    loss = loss + updated_contrast
                predictions += y.numel()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            model.eval()
            # Read-disabled bottleneck must be bitwise invariant to the facts.
            fixture = [p for p in example(random.Random(7))[0]]
            probe, _ = encode(fixture)
            if True:
                model.enabled = False
                with torch.no_grad():
                    out = model(probe)
                    assert torch.equal(probe[0, -23:], probe[1, -23:])
                    assert torch.equal(probe[2, -23:], probe[3, -23:])
                    torch.testing.assert_close(out[0], out[1], atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(out[2], out[3], atol=1e-5, rtol=1e-5)
                    for i, j in ((0,1),(2,3)):
                        assert torch.equal(model(probe[i:i+1]), model(probe[j:j+1]))
            result = {f"fact_{int(f)}_query_{int(q)}_overwrite_{int(o)}":
                      {m: metric(model, f, q, o, m) for m in ("aligned", "off", "rotated_values", "oracle_key", "oracle_local_value")}
                      for f in (False, True) for q in (False, True) for o in (False, True)}
            result['new_names_new_surface'] = {
                m: metric(model, True, True, True, m, NEW_KEYS)
                for m in ('aligned', 'off', 'rotated_values', 'oracle_key', 'oracle_local_value')}
            print(json.dumps(dict(seed=args.seed, steps=args.steps, randomized_layout=randomized,
                                  layout_histogram=dict(layouts), predictions=predictions,
                                  record_slots=True, balance_roles=True, entity_keys=True, erase_alpha=.5, alignment_weight=alignment_weight,
                                  recency=float(model.recency.detach()),
                                  parameters=sum(p.numel() for p in model.parameters()),
                                  results=result)), flush=True)


if __name__ == "__main__":
    main()
