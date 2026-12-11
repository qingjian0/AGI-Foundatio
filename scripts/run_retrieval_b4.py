"""Train and evaluate B4 fact-segmented retrieval with deterministic value extraction."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch import nn

from agi_ai.architecture_modules import instantiate_candidate
from agi_ai.retrieval_segments import parse_retrieval_prompt
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.run_g1_candidate import encode
from scripts.run_retrieval_ablation import add_unknown_examples
from scripts.run_retrieval_diagnostic import build_retrieval_examples

SEEDS = (17,  29, 43)
MAX_FACTS = 12
KEY_ALPHABET = "0123456789ABCDEF"


class FactSegmentedHeads(nn.Module):
    """Shared query/key projection, fact-index matcher, and answerability router."""
    def __init__(self, width: int, max_facts: int = MAX_FACTS):
        super().__init__()
        self.query_projection = nn.Linear(width, width, bias=False)
        self.key_projection = nn.Linear(width, width, bias=False)
        # Route must inspect query-to-fact evidence; query-only routing cannot
        # determine whether a key is present in the current fact set.
        self.route = nn.Linear(width + 4, 2)
        self.max_facts = max_facts

    @staticmethod
    def _pool(hidden: torch.Tensor, start: int, end: int) -> torch.Tensor:
        if start < 0 or end <= start or end > hidden.shape[1]:
            raise ValueError(f"invalid hidden-state span [{start}, {end})")
        return hidden[:, start:end].mean(dim=1)

    def forward(self, hidden: torch.Tensor, parsed):
        query_hidden = self._pool(hidden, parsed.query_start, parsed.query_end)
        query = self.query_projection(query_hidden)
        fact_vectors = []
        for fact in parsed.facts:
            fact_hidden = self._pool(hidden, fact.key_start, fact.key_end)
            fact_vectors.append(self.key_projection(fact_hidden))
        keys = torch.cat(fact_vectors, dim=0)
        scores = torch.matmul(query, keys.transpose(0, 1)) / (hidden.shape[-1] ** 0.5)
        top = torch.topk(scores, k=min(2, scores.shape[-1]), dim=-1).values
        best = top[:, 0:1]
        second = top[:, 1:2] if top.shape[-1] > 1 else torch.zeros_like(best)
        margin = best - second
        log_partition = torch.logsumexp(scores, dim=-1, keepdim=True) - math.log(len(parsed.facts))
        route_features = torch.cat((query, best, second, margin, log_partition), dim=-1)
        route_logits = self.route(route_features)
        return scores, route_logits


def _hidden(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    captured = []
    hook = model.output_norm.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output)
    )
    try:
        model(input_ids)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("expected one output_norm activation")
    return captured[0]


def _rename_keys(row, seed: int):
    """Apply a deterministic bijective key renaming to an OOD prompt."""
    rng = random.Random(seed)
    renamed = list(KEY_ALPHABET)
    rng.shuffle(renamed)
    mapping = dict(zip(KEY_ALPHABET, renamed))
    parsed = parse_retrieval_prompt(row.prompt)
    ordered_facts = list(parsed.facts)
    rng.shuffle(ordered_facts)
    facts = [f"{mapping[f.key]}={f.value}" for f in ordered_facts]
    prompt = f"F:{';'.join(facts)};Q={mapping[parsed.query_key]} <A>"
    from agi_ai.benchmark import TaskExample
    metadata = dict(row.metadata)
    old_target_index = int(metadata["target_index"])
    new_target_index = next(i for i, fact in enumerate(ordered_facts) if fact.index == old_target_index)
    target_value = metadata["target_value"]
    metadata["target_index"] = str(new_target_index)
    target = f"P{new_target_index:X}V{target_value}"
    return TaskExample(row.task, row.split, prompt, target, metadata)


def _examples(seed: int, split: str, examples_per_condition: int):
    rows = build_retrieval_examples(seed, split, examples_per_condition)
    if split == "ood":
        rows = [_rename_keys(row, seed * 1_000_003 + i) for i, row in enumerate(rows)]
    return add_unknown_examples(rows, seed)


def _forward_one(model, heads, prompt, device):
    ids = encode(prompt, device).unsqueeze(0)
    parsed = parse_retrieval_prompt(prompt)
    hidden = _hidden(model, ids)
    scores, route_logits = heads(hidden, parsed)
    return scores[0], route_logits[0], parsed


def _loss_one(model, heads, row, device):
    scores, route_logits, parsed = _forward_one(model, heads, row.prompt, device)
    answerable = row.metadata.get("answerable", "true") == "true"
    route_label = torch.tensor([1 if answerable else 0], dtype=torch.long, device=device)
    route_loss = F.cross_entropy(route_logits.unsqueeze(0), route_label)
    if answerable:
        target_index = int(row.metadata["target_index"])
        if target_index >= len(parsed.facts):
            raise ValueError("gold index outside parsed fact list")
        loc_label = torch.tensor([target_index], dtype=torch.long, device=device)
        loc_loss = F.cross_entropy(scores.unsqueeze(0), loc_label)
    else:
        loc_loss = route_loss.new_zeros(())
    return loc_loss + route_loss, float(loc_loss.detach()), float(route_loss.detach())


@torch.no_grad()
def _predict(model, heads, prompt, device):
    scores, route_logits, parsed = _forward_one(model, heads, prompt, device)
    route = int(route_logits.argmax().item())
    selected = int(scores.argmax().item())
    fact = parsed.facts[selected]
    raw = prompt.encode("utf-8")
    value = raw[fact.value_start:fact.value_end].decode("utf-8")
    prediction = f"P{selected:X}V{value}" if route == 1 else "UNKNOWN"
    return prediction, ("answerable" if route == 1 else "unknown"), selected, value


@torch.no_grad()
def evaluate(model, heads, rows, device):
    answerable = [r for r in rows if r.metadata.get("answerable", "true") == "true"]
    unknown = [r for r in rows if r.metadata.get("answerable", "true") == "false"]
    selected_correct = copy_correct = joint_correct = unknown_correct = 0
    answerable_route_correct = 0
    extraction_integrity_correct = 0
    routes = defaultdict(int)
    # [joint correct, selected correct, copied value correct, answerable count, unknown correct, unknown count]
    by_condition = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])
    started = time.perf_counter()
    for row in rows:
        pred, route, selected, predicted_value = _predict(model, heads, row.prompt, device)
        parsed_row = parse_retrieval_prompt(row.prompt)
        extraction_integrity_correct += int(predicted_value == parsed_row.facts[selected].value)
        routes[route] += 1
        joint_correct += int(pred == row.target)
        if row in answerable:
            target_index = int(row.metadata["target_index"])
            selected_correct += int(selected == target_index)
            value_is_correct = predicted_value == row.metadata["target_value"]
            copy_correct += int(value_is_correct)
            answerable_route_correct += int(route == "answerable")
            key = "/".join((row.metadata["fact_count"], row.metadata["target_position"],
                            row.metadata["value_length"]))
            bucket = by_condition[key]
            bucket[0] += int(pred == row.target)
            bucket[1] += int(selected == target_index)
            bucket[2] += int(value_is_correct)
            bucket[3] += 1
            bucket[6] += int(route == "answerable")
        else:
            unknown_correct += int(pred == "UNKNOWN")
            key = "/".join((row.metadata["fact_count"], row.metadata["target_position"],
                            row.metadata["value_length"]))
            by_condition[key][4] += int(pred == "UNKNOWN")
            by_condition[key][5] += 1
    elapsed = time.perf_counter() - started
    return {
        "examples": len(rows),
        "joint_exact_match": joint_correct / max(1, len(rows)),
        "fact_selection_accuracy_answerable_only": selected_correct / max(1, len(answerable)),
        "value_copy_exact_match_answerable_only": copy_correct / max(1, len(answerable)),
        "value_extraction_integrity": extraction_integrity_correct / max(1, len(rows)),
        "value_extraction_integrity_definition": "parser span equals parsed fact value; parser consistency only, not learned copying",
        "unknown_accuracy": unknown_correct / max(1, len(unknown)),
        "answerable_route_accuracy": answerable_route_correct / max(1, len(answerable)),
        "answerable_examples": len(answerable), "unknown_examples": len(unknown),
        "route_counts": dict(routes),
        "by_condition": {
            k: {
                "joint_exact_match_answerable": v[0] / max(1, v[3]),
                "joint_exact_match_all": (v[0] + v[4]) / max(1, v[3] + v[5]),
                "fact_selection_accuracy": v[1] / max(1, v[3]),
                "value_copy_exact_match": v[2] / max(1, v[3]),
                "answerable_examples": v[3],
                "answerable_route_accuracy": v[6] / max(1, v[3]),
                "unknown_correct": v[4], "unknown_examples": v[5],
                "unknown_accuracy": v[4] / max(1, v[5]),
            } for k, v in sorted(by_condition.items())
        },
        "latency_ms_per_example": elapsed * 1000 / max(1, len(rows)),
    }


def run(seed=17, steps=100, batch_size=8, examples_per_condition=8):
    if seed not in SEEDS or min(steps, batch_size, examples_per_condition) < 1:
        raise ValueError("invalid seed or run dimensions")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    candidate = next(x for x in compile_portfolio(generate_candidates())
                     if x["candidate_id"] == "EPI-005")
    model = instantiate_candidate(candidate).to(device)
    heads = FactSegmentedHeads(model.width).to(device)
    train = _examples(seed, "train", examples_per_condition)
    ood = _examples(seed, "ood", examples_per_condition)
    context = int(model.context_length)
    if max(len(r.prompt.encode("utf-8")) for r in train + ood) > context:
        raise ValueError("prompt exceeds model context")
    params = list(model.parameters()) + list(heads.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    losses, loc_losses, route_losses = [], [], []
    started = time.perf_counter()
    model.train(); heads.train()
    for step in range(steps):
        batch = random.choices(train, k=batch_size)
        optimizer.zero_grad(set_to_none=True)
        outputs = [_loss_one(model, heads, row, device) for row in batch]
        loss = torch.stack([x[0] for x in outputs]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        loc_losses.append(sum(x[1] for x in outputs) / len(outputs))
        route_losses.append(sum(x[2] for x in outputs) / len(outputs))
    train_seconds = time.perf_counter() - started
    model.eval(); heads.eval()
    train_metrics = evaluate(model, heads, train, device)
    ood_metrics = evaluate(model, heads, ood, device)
    dataset_hash = hashlib.sha256("\n".join(r.prompt + "|" + r.target for r in train).encode()).hexdigest()
    ood_dataset_hash = hashlib.sha256("\n".join(r.prompt + "|" + r.target for r in ood).encode()).hexdigest()
    return {
        "schema_version": "fact-segmented-retrieval-b4-v1",
        "candidate_id": "EPI-005", "arm": "B4", "seed": seed,
        "protocol": {
            "steps": steps, "batch_size": batch_size,
            "examples_per_condition": examples_per_condition, "conditions": 27,
            "train_examples": len(train), "ood_examples": len(ood),
            "optimizer": "AdamW", "learning_rate": 1e-3,
            "ood_key_renaming": "per-example deterministic bijection",
            "value_extraction": "parser-provided span from model-selected fact",
            "gold_index_or_value_at_inference": False,
            "train_dataset_sha256": dataset_hash,
            "ood_dataset_sha256": ood_dataset_hash,
        },
        "base_parameters": model.trainable_parameter_count(),
        "auxiliary_parameters": sum(p.numel() for p in heads.parameters()),
        "train": train_metrics, "ood": ood_metrics,
        "optimization": {
            "seconds": train_seconds, "first_loss": losses[0], "last_loss": losses[-1],
            "last_mean_localization_loss": sum(loc_losses[-10:]) / len(loc_losses[-10:]),
            "last_mean_route_loss": sum(route_losses[-10:]) / len(route_losses[-10:]),
        },
        "promotion_thresholds": {
            "fact_selection": 0.90, "unknown_accuracy": 0.90,
            "joint_exact_match": 0.90, "value_extraction_integrity": 1.0,
            "required_seeds": list(SEEDS),
        },
        "warning": "Synthetic structured retrieval experiment; not a general language capability score.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--examples-per-condition", type=int, default=8)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.seed, args.steps, args.batch_size, args.examples_per_condition)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seed": args.seed, "ood": report["ood"],
                      "optimization": report["optimization"]}), flush=True)


if __name__ == "__main__":
    main()
