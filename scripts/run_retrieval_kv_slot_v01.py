"""Fact-slot content-addressed retrieval pilot (G4.2).

One slot is built per fact, not per prompt byte. The learned mechanism selects
a fact slot from a shared query/key encoder; copying the selected raw value is
deterministic and is not claimed as learned language generation.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from scripts.architecture_retrieval_stress_v03 import Example, build_suite, parse_prompt
from scripts.retrieval_pointer_v03 import append_unknown_query


def _serial(sample_id: str) -> str:
    return sample_id.removesuffix("-unknown").rsplit("-", 1)[-1]


def add_unknown(
    rows: list[Example],
    reserved_keys: set[str] | None = None,
    absent_keys_by_serial: dict[str, str] | None = None,
) -> list[Example]:
    used = set(reserved_keys or set())
    result = []
    for row in rows:
        explicit = (absent_keys_by_serial or {}).get(_serial(row.sample_id))
        prompt = append_unknown_query(row.prompt, absent_key=explicit, reserved_keys=used)
        _, query_key = parse_prompt(prompt)
        used.add(query_key)
        metadata = dict(row.metadata)
        metadata.update({
            "target_index": "-1",
            "target_key": query_key,
            "target_value": "",
            "answerable": "false",
        })
        result.append(Example(
            sample_id=row.sample_id + "-unknown",
            split=row.split + "-unknown",
            prompt=prompt,
            target="UNKNOWN",
            metadata=metadata,
        ))
    return result


def build_splits(seed: int, examples_per_fact_count: int) -> tuple[list[Example], dict[str, list[Example]]]:
    suite = build_suite(seed=seed, examples_per_fact_count=examples_per_fact_count)
    heldout_by_serial = {
        _serial(row.sample_id): row.metadata["target_key"]
        for row in suite["unknown_ood"]
    }
    heldout = set(heldout_by_serial.values())
    train = list(suite["train"]) + add_unknown(
        suite["train"], reserved_keys=heldout
    )
    evaluations: dict[str, list[Example]] = {}
    for name in ("assignment_ood", "key_ood", "format_ood"):
        rows = suite[name]
        paired = heldout_by_serial if name in {"assignment_ood", "format_ood"} else None
        evaluations[name] = list(rows) + add_unknown(
            rows, absent_keys_by_serial=paired
        )
    evaluations["unknown_ood"] = list(suite["unknown_ood"])
    return train, evaluations


def _encode_strings(strings: list[str], encoder: "SharedKeyEncoder", device: torch.device) -> Tensor:
    if not strings:
        raise ValueError("key encoder requires at least one string")
    encoded = [list(value.encode("utf-8")) for value in strings]
    lengths = torch.tensor([len(value) for value in encoded], dtype=torch.long)
    width = int(lengths.max().item())
    token_ids = torch.zeros((len(encoded), width), dtype=torch.long, device=device)
    for index, value in enumerate(encoded):
        token_ids[index, :len(value)] = torch.tensor(value, dtype=torch.long, device=device)
    return encoder(token_ids, lengths)


class SharedKeyEncoder(nn.Module):
    """One byte-level encoder shared by query keys and fact keys."""

    def __init__(self, embedding_dim: int = 32, hidden_dim: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(256, embedding_dim, padding_idx=0)
        self.encoder = nn.GRU(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)

    def forward(self, token_ids: Tensor, lengths: Tensor) -> Tensor:
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        joined = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        return self.norm(joined)


class FactSlotRetriever(nn.Module):
    """Differentiable content addressing over one encoded slot per key/value fact."""

    def __init__(self, embedding_dim: int = 32, hidden_dim: int = 32):
        super().__init__()
        self.key_encoder = SharedKeyEncoder(embedding_dim, hidden_dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.0))
        self.route = nn.Sequential(
            nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1)
        )

    def forward(
        self, query_keys: list[str], fact_keys: list[list[str]], device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch_size = len(query_keys)
        max_facts = max(len(keys) for keys in fact_keys)
        query_vectors = F.normalize(
            _encode_strings(query_keys, self.key_encoder, device), dim=-1
        )
        flat_keys: list[str] = []
        valid: list[bool] = []
        for keys in fact_keys:
            flat_keys.extend(keys)
            valid.extend([True] * len(keys))
            flat_keys.extend([keys[0]] * (max_facts - len(keys)))
            valid.extend([False] * (max_facts - len(keys)))
        fact_vectors = F.normalize(
            _encode_strings(flat_keys, self.key_encoder, device), dim=-1
        ).view(batch_size, max_facts, -1)
        scores = torch.einsum("bd,bnd->bn", query_vectors, fact_vectors)
        valid_mask = torch.tensor(valid, dtype=torch.bool, device=device).view(batch_size, max_facts)
        scores = scores.masked_fill(~valid_mask, -1e4)
        top_values = scores.topk(k=min(2, max_facts), dim=-1).values
        top1 = top_values[:, 0]
        margin = top1 - top_values[:, 1] if max_facts > 1 else torch.ones_like(top1)
        route_logits = self.route(torch.stack((top1, margin), dim=-1)).squeeze(-1)
        return scores * self.logit_scale.exp().clamp(max=100.0), route_logits, scores


def _parse_row(row: Example) -> tuple[list[tuple[str, str]], str, int | None, bool]:
    facts, query = parse_prompt(row.prompt)
    # Derive locator supervision from the prompt facts and query, independently
    # of the row target string. Metadata is only used to verify the split label.
    indices = [index for index, (key, _) in enumerate(facts) if key == query]
    answerable = bool(indices)
    if answerable and len(indices) != 1:
        raise ValueError("query key must resolve to exactly one fact slot")
    if answerable != (row.metadata["answerable"] == "true"):
        raise ValueError(f"answerability metadata disagrees with prompt for {row.sample_id}")
    return facts, query, indices[0] if answerable else None, answerable


def _batch(rows: list[Example], device: torch.device):
    parsed = [_parse_row(row) for row in rows]
    query_keys = [item[1] for item in parsed]
    fact_keys = [[key for key, _ in item[0]] for item in parsed]
    labels = torch.tensor(
        [item[2] if item[2] is not None else 0 for item in parsed],
        dtype=torch.long, device=device,
    )
    answerable = torch.tensor(
        [item[3] for item in parsed], dtype=torch.float32, device=device
    )
    return parsed, query_keys, fact_keys, labels, answerable


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@torch.no_grad()
def evaluate(
    model: FactSlotRetriever,
    rows: list[Example],
    device: torch.device,
) -> dict[str, Any]:
    total = correct = answerable_count = answerable_correct = 0
    locator_correct = value_correct = false_unknown = 0
    unknown_count = unknown_correct = unknown_false_accept = 0
    by_fact: dict[str, dict[str, int]] = defaultdict(
        lambda: {"correct": 0, "examples": 0, "answerable": 0,
                 "answerable_correct": 0, "unknown": 0, "unknown_correct": 0}
    )
    score_answerable: list[float] = []
    score_unknown: list[float] = []
    model.eval()
    for start in range(0, len(rows), 32):
        chunk = rows[start:start + 32]
        parsed, queries, fact_keys, labels, answerable_labels = _batch(chunk, device)
        logits, route_logits, raw_scores = model(queries, fact_keys, device)
        selected = logits.argmax(dim=-1)
        answerable_pred = route_logits >= 0
        for index, row in enumerate(chunk):
            facts, _query, gold_index, is_answerable = parsed[index]
            fact_count = str(row.metadata["fact_count"])
            bucket = by_fact[fact_count]
            total += 1
            bucket["examples"] += 1
            if is_answerable:
                answerable_count += 1
                bucket["answerable"] += 1
                score_answerable.append(float(raw_scores[index].max().item()))
                predicted_unknown = not bool(answerable_pred[index].item())
                false_unknown += int(predicted_unknown)
                if predicted_unknown:
                    prediction = "UNKNOWN"
                else:
                    predicted_index = int(selected[index].item())
                    predicted_value = facts[predicted_index][1]
                    prediction = f"P{predicted_index:02X}V{predicted_value}"
                    locator_correct += int(predicted_index == gold_index)
                    value_correct += int(predicted_value == row.metadata["target_value"])
                is_correct = prediction == row.target
                answerable_correct += int(is_correct)
                bucket["answerable_correct"] += int(is_correct)
            else:
                unknown_count += 1
                bucket["unknown"] += 1
                score_unknown.append(float(raw_scores[index].max().item()))
                predicted_unknown = not bool(answerable_pred[index].item())
                unknown_correct += int(predicted_unknown)
                bucket["unknown_correct"] += int(predicted_unknown)
                unknown_false_accept += int(not predicted_unknown)
                prediction = "UNKNOWN" if predicted_unknown else "ACCEPTED"
                is_correct = predicted_unknown
            correct += int(is_correct)
            bucket["correct"] += int(is_correct)
    return {
        "examples": total,
        "joint_exact_match": _ratio(correct, total),
        "answerable_examples": answerable_count,
        "answerable_exact_match": _ratio(answerable_correct, answerable_count),
        "key_localization_accuracy": _ratio(locator_correct, answerable_count - false_unknown),
        "value_copy_exact_match": _ratio(value_correct, answerable_count - false_unknown),
        "false_unknown_rate": _ratio(false_unknown, answerable_count),
        "unknown_examples": unknown_count,
        "unknown_accuracy": _ratio(unknown_correct, unknown_count),
        "unknown_false_accept_rate": _ratio(unknown_false_accept, unknown_count),
        "mean_max_similarity_answerable": (
            sum(score_answerable) / len(score_answerable) if score_answerable else None
        ),
        "mean_max_similarity_unknown": (
            sum(score_unknown) / len(score_unknown) if score_unknown else None
        ),
        "by_fact_count": {
            key: {
                "examples": value["examples"],
                "joint_exact_match": _ratio(value["correct"], value["examples"]),
                "answerable_examples": value["answerable"],
                "answerable_exact_match": _ratio(
                    value["answerable_correct"], value["answerable"]
                ),
                "unknown_examples": value["unknown"],
                "unknown_accuracy": _ratio(
                    value["unknown_correct"], value["unknown"]
                ),
            }
            for key, value in sorted(by_fact.items(), key=lambda pair: int(pair[0]))
        },
    }


def run(
    seed: int = 17,
    steps: int = 400,
    batch_size: int = 16,
    examples_per_fact_count: int = 4,
    device_name: str = "cpu",
) -> dict[str, Any]:
    if seed not in {17, 29, 43} or min(steps, batch_size, examples_per_fact_count) < 1:
        raise ValueError("invalid seed or run dimensions")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device(device_name)
    train, evaluations = build_splits(seed, examples_per_fact_count)
    model = FactSlotRetriever().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    losses: list[float] = []
    started = time.perf_counter()
    model.train()
    for _ in range(steps):
        batch_rows = random.choices(train, k=batch_size)
        parsed, queries, fact_keys, labels, answerable = _batch(batch_rows, device)
        optimizer.zero_grad(set_to_none=True)
        logits, route_logits, _ = model(queries, fact_keys, device)
        locator_rows = answerable.bool()
        locator_loss = (
            F.cross_entropy(logits[locator_rows], labels[locator_rows])
            if bool(locator_rows.any()) else logits.sum() * 0.0
        )
        route_loss = F.binary_cross_entropy_with_logits(route_logits, answerable)
        loss = locator_loss + 0.5 * route_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite fact-slot loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    model.eval()
    train_metrics = evaluate(model, train, device)
    eval_metrics = {
        name: evaluate(model, rows, device)
        for name, rows in evaluations.items()
    }
    oracle = {}
    for name, rows in evaluations.items():
        correct = 0
        for row in rows:
            facts, query_key = parse_prompt(row.prompt)
            match = next(
                ((index, value) for index, (key, value) in enumerate(facts)
                 if key == query_key),
                None,
            )
            prediction = (
                "UNKNOWN" if match is None
                else f"P{match[0]:02X}V{match[1]}"
            )
            correct += int(prediction == row.target)
        oracle[name] = {
            "examples": len(rows),
            "correct": correct,
            "exact_match": _ratio(correct, len(rows)),
            "contract": "prompt-only exact key match + deterministic raw-value copy",
        }
    return {
        "schema_version": "retrieval-kv-slot-v01",
        "method": "shared byte key encoder + one learned slot per fact + cosine content addressing",
        "candidate_id": "EPI-005",
        "arm": "B4_fact_slot_kv",
        "seed": seed,
        "protocol": {
            "steps": steps,
            "batch_size": batch_size,
            "examples_per_fact_count": examples_per_fact_count,
            "fact_counts": [4, 8, 12, 16, 24, 32],
            "train_examples": len(train),
            "answerable_train_examples": sum(
                row.metadata["answerable"] == "true" for row in train
            ),
            "unknown_train_examples": sum(
                row.metadata["answerable"] == "false" for row in train
            ),
            "fact_slots_per_example": "one per parsed key=value fact",
            "value_copy": "deterministic raw-value copy after learned slot selection",
        },
        "train": train_metrics,
        "evaluation": eval_metrics,
        "oracle_controls": oracle,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "optimization": {
            "seconds": elapsed,
            "first_loss": losses[0],
            "final_loss": losses[-1],
            "mean_last_10_loss": sum(losses[-10:]) / min(10, len(losses)),
        },
        "warning": (
            "Synthetic retrieval-mechanism experiment. Key selection is learned "
            "content addressing; raw-value copying is deterministic, not learned "
            "generation. No broad language or AGI capability claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(17, 29, 43), default=17)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--examples-per-fact-count", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(
        args.seed, args.steps, args.batch_size,
        args.examples_per_fact_count, args.device,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "arm": result["arm"],
        "seed": result["seed"],
        "train_answerable_em": result["train"]["answerable_exact_match"],
        "evaluation": {
            name: {
                "answerable_em": metrics["answerable_exact_match"],
                "unknown_accuracy": metrics["unknown_accuracy"],
                "unknown_false_accept_rate": metrics["unknown_false_accept_rate"],
            }
            for name, metrics in result["evaluation"].items()
        },
        "seconds": result["optimization"]["seconds"],
        "report": str(args.report),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
