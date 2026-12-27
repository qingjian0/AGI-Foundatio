"""Inference-complete B0-B3 ablation on the v0.3 retrieval stress suite."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch import nn

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.architecture_retrieval_stress_v03 import build_suite, Example, parse_prompt
from scripts.retrieval_pointer_v03 import (
    append_unknown_query, format_prediction, parse_prediction_v03, target_source_span,
)

ARMS = ("B0", "B1", "B2", "B3")
SEEDS = (17, 29, 43)
MAX_FACTS = 32
MAX_VALUE_BYTES = 16


def encode(text: str, device: torch.device) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long, device=device)


def add_unknown(
    rows: list[Example],
    reserved_keys: set[str] | None = None,
    absent_keys_by_serial: dict[str, str] | None = None,
) -> list[Example]:
    result = list(rows)
    used_keys = set() if reserved_keys is None else reserved_keys
    for row in rows:
        metadata = dict(row.metadata)
        serial = row.sample_id.rsplit("-", 1)[-1]
        explicit_key = (absent_keys_by_serial or {}).get(serial)
        unknown_prompt = append_unknown_query(
            row.prompt, absent_key=explicit_key, reserved_keys=used_keys
        )
        _, absent_key = parse_prompt(unknown_prompt)
        used_keys.add(absent_key)
        metadata.update({"target_index": "-1", "target_key": absent_key,
                         "target_value": "", "answerable": "false"})
        result.append(Example(
            sample_id=row.sample_id + "-unknown", split=row.split + "-unknown",
            prompt=unknown_prompt, target="UNKNOWN", metadata=metadata,
        ))
    return result


class RetrievalHeads(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.position = nn.Linear(width, MAX_FACTS)
        self.length = nn.Linear(width, MAX_VALUE_BYTES)
        self.route = nn.Linear(width, 2)

    def forward(self, hidden: torch.Tensor, prompt_length: int):
        prompt_hidden = hidden[:, :prompt_length]
        query = self.query(prompt_hidden[:, -1])
        pointer = torch.einsum("bd,btd->bt", query, self.key(prompt_hidden)) / (hidden.shape[-1] ** 0.5)
        return self.position(query), pointer, self.length(query), self.route(query)


def forward_with_hidden(model, sequence):
    captured = []
    hook = model.output_norm.register_forward_hook(
        lambda _module, _inputs, output: captured.append(output)
    )
    try:
        logits = model(sequence)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("output_norm hook did not capture exactly one activation")
    return captured[0], logits


def example_loss(model, heads, row: Example, arm: str, device):
    prompt_ids = encode(row.prompt, device)
    target_ids = encode(row.target + "\n", device)
    sequence = torch.cat((prompt_ids, target_ids[:-1])).unsqueeze(0)
    hidden, logits = forward_with_hidden(model, sequence)
    start = prompt_ids.numel() - 1
    ar_loss = F.cross_entropy(logits[0, start:start + target_ids.numel()], target_ids)
    if arm == "B0":
        return ar_loss

    pos_logits, pointer_logits, length_logits, route_logits = heads(hidden, prompt_ids.numel())
    answerable = row.metadata["answerable"] == "true"
    total = ar_loss
    if answerable:
        position = int(row.metadata["target_index"])
        total = total + 0.1 * F.cross_entropy(
            pos_logits, torch.tensor([position], device=device)
        )
        if arm in {"B2", "B3"}:
            span_start, span_length = target_source_span(
                row.prompt, row.metadata["target_key"], target_index=position
            )
            total = total + 0.1 * F.cross_entropy(
                pointer_logits, torch.tensor([span_start], device=device)
            )
            total = total + 0.1 * F.cross_entropy(
                length_logits, torch.tensor([span_length - 1], device=device)
            )
    if arm == "B3":
        route_label = torch.tensor([1 if answerable else 0], device=device)
        total = total + 0.05 * F.cross_entropy(route_logits, route_label)
    return total


@torch.no_grad()
def autoregressive(model, prompt: str, device, max_new_bytes: int = 24) -> str:
    ids = encode(prompt, device).unsqueeze(0)
    generated = []
    for _ in range(max_new_bytes):
        token = int(model(ids)[0, -1].argmax().item())
        if token == 10:
            break
        generated.append(token)
        ids = torch.cat((ids, torch.tensor([[token]], device=device)), dim=1)
    return bytes(generated).decode("utf-8", errors="replace")


@torch.no_grad()
def predict(model, heads, row: Example, arm: str, device) -> tuple[str, str]:
    if arm == "B0":
        return autoregressive(model, row.prompt, device), "autoregressive"
    prompt_ids = encode(row.prompt, device).unsqueeze(0)
    hidden, _ = forward_with_hidden(model, prompt_ids)
    pos_logits, pointer_logits, length_logits, route_logits = heads(hidden, prompt_ids.shape[1])
    valid_positions = int(row.metadata["fact_count"])
    constrained_position_logits = pos_logits[0].clone()
    constrained_position_logits[valid_positions:] = float("-inf")
    position = int(constrained_position_logits.argmax().item())
    if arm == "B1":
        generated = autoregressive(model, row.prompt, device)
        if generated == "UNKNOWN":
            return "UNKNOWN", "autoregressive-unknown"
        _, value = parse_prediction_v03(generated)
        return format_prediction(position, value or ""), "locator+autoregressive"
    route = int(route_logits[0].argmax().item()) if arm == "B3" else 1
    if route == 0:
        return "UNKNOWN", "unknown-route"
    length = int(length_logits[0].argmax().item()) + 1
    scores = pointer_logits[0].clone()
    if length > scores.numel():
        raise ValueError("predicted copy length exceeds prompt")
    scores[scores.numel() - length + 1:] = float("-inf")
    span_start = int(scores.argmax().item())
    raw = row.prompt.encode("utf-8")
    copied = raw[span_start:span_start + length].decode("utf-8", errors="replace")
    return format_prediction(position, copied), "pointer-copy"


@torch.no_grad()
def evaluate(model, heads, rows, arm, device):
    total = correct = answerable = located = copied = unknown = unknown_correct = 0
    answerable_correct = false_unknown = unknown_false_accept = 0
    routes = defaultdict(int)
    by_fact = defaultdict(lambda: [0, 0])
    for row in rows:
        prediction, route = predict(model, heads, row, arm, device)
        routes[route] += 1
        total += 1
        correct += int(prediction == row.target)
        if row.metadata["answerable"] == "true":
            answerable += 1
            answerable_correct += int(prediction == row.target)
            false_unknown += int(prediction == "UNKNOWN")
            position, value = parse_prediction_v03(prediction)
            located += int(position == int(row.metadata["target_index"]))
            copied += int(value == row.metadata["target_value"])
        else:
            unknown += 1
            unknown_correct += int(prediction == "UNKNOWN")
            unknown_false_accept += int(prediction != "UNKNOWN")
        key = row.metadata["fact_count"]
        by_fact[key][0] += int(prediction == row.target)
        by_fact[key][1] += 1
    return {
        "examples": total, "correct": correct, "joint_exact_match": correct / max(1, total),
        "answerable_exact_match": answerable_correct / max(1, answerable),
        "false_unknown_rate": false_unknown / max(1, answerable),
        "unknown_false_accept_rate": unknown_false_accept / max(1, unknown),
        "key_localization_accuracy": located / max(1, answerable),
        "value_copy_exact_match": copied / max(1, answerable),
        "unknown_accuracy": unknown_correct / max(1, unknown),
        "answerable_examples": answerable, "unknown_examples": unknown,
        "route_counts": dict(routes),
        "by_fact_count": {k: {"correct": v[0], "examples": v[1],
                              "exact_match": v[0] / v[1]} for k, v in sorted(by_fact.items())},
    }



@torch.no_grad()
def evaluate_cross_controls(model, heads, rows, device):
    """C0-C3 controls: independently oracle/learned locator and value copy."""
    answerable_rows = [row for row in rows if row.metadata["answerable"] == "true"]
    results = {}
    for name, oracle_locator, oracle_copy in (
        ("C0_oracle_locator_oracle_copy", True, True),
        ("C1_oracle_locator_learned_copy", True, False),
        ("C2_learned_locator_oracle_copy", False, True),
        ("C3_learned_locator_learned_copy", False, False),
    ):
        exact = located = copied = 0
        for row in answerable_rows:
            prompt_ids = encode(row.prompt, device).unsqueeze(0)
            hidden, _ = forward_with_hidden(model, prompt_ids)
            pos_logits, pointer_logits, length_logits, _ = heads(hidden, prompt_ids.shape[1])
            gold_position = int(row.metadata["target_index"])
            valid_positions = int(row.metadata["fact_count"])
            constrained_position_logits = pos_logits[0].clone()
            constrained_position_logits[valid_positions:] = float("-inf")
            position = gold_position if oracle_locator else int(constrained_position_logits.argmax().item())
            if oracle_copy:
                value = row.metadata["target_value"]
            else:
                length = int(length_logits[0].argmax().item()) + 1
                scores = pointer_logits[0].clone()
                scores[scores.numel() - length + 1:] = float("-inf")
                span_start = int(scores.argmax().item())
                raw = row.prompt.encode("utf-8")
                value = raw[span_start:span_start + length].decode("utf-8", errors="replace")
            gold_value = row.metadata["target_value"]
            located += int(position == gold_position)
            copied += int(value == gold_value)
            exact += int(position == gold_position and value == gold_value)
        count = len(answerable_rows)
        results[name] = {
            "examples": count,
            "joint_exact_match": exact / count if count else None,
            "locator_accuracy": located / count if count else None,
            "copy_exact_match": copied / count if count else None,
        }
    return results

def run(arm: str, seed: int, steps: int = 100, batch_size: int = 4,
        examples_per_fact_count: int = 4, device_name: str = "cpu") -> dict:
    if arm not in ARMS or seed not in SEEDS or min(steps, batch_size, examples_per_fact_count) < 1:
        raise ValueError("invalid arm, seed, or run dimensions")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device(device_name)
    suite = build_suite(seed, examples_per_fact_count)
    # The unknown_ood rows are the canonical held-out absent-key set for the
    # assignment OOD examples. Reuse those keys for the alternate-format view
    # of the same underlying examples, and reserve them before training
    # augmentation so the model never sees an OOD unknown query key in train.
    eval_unknown_by_serial = {
        row.sample_id.removesuffix("-unknown").rsplit("-", 1)[-1]: row.metadata["target_key"]
        for row in suite["unknown_ood"]
    }
    heldout_unknown_keys = set(eval_unknown_by_serial.values())
    train = add_unknown(suite["train"], reserved_keys=set(heldout_unknown_keys))
    eval_splits = {}
    for name, rows in suite.items():
        if name == "train":
            continue
        if name == "unknown_ood":
            eval_splits[name] = rows
        elif name in {"assignment_ood", "format_ood"}:
            eval_splits[name] = add_unknown(rows, absent_keys_by_serial=eval_unknown_by_serial)
        else:
            eval_splits[name] = add_unknown(rows)
    item = next(row for row in compile_portfolio(generate_candidates())
                if row["candidate_id"] == "EPI-005")
    model = instantiate_candidate(item).to(device)
    max_prompt_bytes = max(len(row.prompt.encode("utf-8"))
                           for rows in [train, *eval_splits.values()] for row in rows)
    max_target_bytes = max(len(row.target.encode("utf-8")) + 1
                           for rows in [train, *eval_splits.values()] for row in rows)
    original_context = int(model.context_length)
    # Explicitly enlarge the runtime window so the model does not silently tail-truncate 32-fact prompts.
    model.context_length = max(original_context, max_prompt_bytes + max_target_bytes)
    heads = RetrievalHeads(model.width).to(device)
    parameters = list(model.parameters()) + (list(heads.parameters()) if arm != "B0" else [])
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    model.train()
    if arm != "B0":
        heads.train()
    losses = []
    started = time.perf_counter()
    for _ in range(steps):
        batch = random.choices(train, k=batch_size)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.stack([example_loss(model, heads, row, arm, device) for row in batch]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    model.eval()
    heads.eval()
    train_metrics = evaluate(model, heads, train, arm, device)
    eval_metrics = {name: evaluate(model, heads, rows, arm, device)
                    for name, rows in eval_splits.items()}
    cross_controls = ({
        name: evaluate_cross_controls(model, heads, rows, device)
        for name, rows in eval_splits.items()
    } if arm in {"B2", "B3"} else None)
    return {
        "schema_version": "retrieval-stress-ablation-v03",
        "candidate_id": "EPI-005", "arm": arm, "seed": seed,
        "protocol": {
            "steps": steps, "batch_size": batch_size,
            "examples_per_fact_count": examples_per_fact_count,
            "fact_counts": [4, 8, 12, 16, 24, 32],
            "train_examples_including_unknown": len(train),
            "max_prompt_bytes": max_prompt_bytes,
            "max_target_bytes": max_target_bytes,
            "original_context_length": original_context,
            "runtime_context_length": int(model.context_length),
            "context_override_reason": "prevent silent truncation of full 32-fact prompts",
        },
        "base_parameters": model.trainable_parameter_count(),
        "auxiliary_parameters": sum(p.numel() for p in heads.parameters()) if arm != "B0" else 0,
        "train": train_metrics, "evaluation": eval_metrics, "cross_controls": cross_controls,
        "cross_controls_status": ("valid_both_learned_heads_trained" if arm in {"B2", "B3"}
                                  else "not_applicable_untrained_pointer_copy_head"),
        "optimization": {"seconds": elapsed, "first_loss": losses[0],
                         "final_loss": losses[-1], "mean_last_10_loss": sum(losses[-10:]) / min(10, len(losses))},
        "warning": "Synthetic mechanism ablation; no general language or AGI capability claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--examples-per-fact-count", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.arm, args.seed, args.steps, args.batch_size,
                 args.examples_per_fact_count, args.device)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"arm": args.arm, "seed": args.seed,
                      "train_em": result["train"]["joint_exact_match"],
                      "eval": {k: v["joint_exact_match"] for k, v in result["evaluation"].items()},
                      "report": str(args.report)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
