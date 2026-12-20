"""Train and evaluate ANC-native evidence addresses on compositional byte keys.

This is a small CPU research diagnostic. It trains the existing ANC hidden
space with a symmetric contrastive objective; it does not add address
parameters and does not claim natural-language or AGI capability.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from agi_ai.anc_evidence_bank import ANCEvidenceBank
from agi_ai.anc_omega import ANCOmegaModel

WIDTH = 16
GROUP_DIM = 4
FFN_WIDTH = 32
DEPTH = 2
CONTEXT = 64
PARAMETERS = 7_552
ENTITY_COUNT = 16
ATTRIBUTE_COUNT = 16
SCHEMA = "anc-trained-evidence-address-v1"


def candidate() -> dict[str, Any]:
    return {
        "family": "anc_omega",
        "parameter_target": PARAMETERS,
        "parameter_tolerance_pct": 0.0,
        "factors": {
            "recurrent_update": "grouped_tanh_exact",
            "position": "recurrent_order",
            "depth": DEPTH,
            "context": CONTEXT,
            "hidden_width": WIDTH,
            "group_dim": GROUP_DIM,
            "feed_forward_width": FFN_WIDTH,
            "contraction_bound": 0.95,
        },
    }


def split_pairs() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Deterministic compositional split; every atomic ID appears in train."""
    train, heldout = [], []
    for entity in range(ENTITY_COUNT):
        for attribute in range(ATTRIBUTE_COUNT):
            if (entity * 7 + attribute * 11) % 5 == 0:
                heldout.append((entity, attribute))
            else:
                train.append((entity, attribute))
    if len(train) + len(heldout) != ENTITY_COUNT * ATTRIBUTE_COUNT:
        raise RuntimeError("pair split lost examples")
    if {e for e, _ in train} != set(range(ENTITY_COUNT)):
        raise RuntimeError("training split omitted an entity")
    if {a for _, a in train} != set(range(ATTRIBUTE_COUNT)):
        raise RuntimeError("training split omitted an attribute")
    if set(train) & set(heldout):
        raise RuntimeError("training and held-out pairs overlap")
    return train, heldout


def render_note(pair: tuple[int, int], value: int, style: str) -> str:
    entity, attribute = pair
    if style == "train":
        return f"MEM E{entity:02d} ATTR A{attribute:02d} VAL {value:02X}"
    if style == "shifted":
        return f"RECORD E{entity:02d} FIELD A{attribute:02d} VALUE {value:02X}"
    raise ValueError(f"unknown note template: {style}")


def render_query(pair: tuple[int, int], style: str) -> str:
    entity, attribute = pair
    if style == "train":
        return f"FIND E{entity:02d} ATTR A{attribute:02d}"
    if style == "shifted":
        return f"LOOKUP E{entity:02d} FIELD A{attribute:02d}"
    raise ValueError(f"unknown query template: {style}")


def encode_texts(texts: list[str]) -> Tensor:
    encoded = [list(text.encode("ascii")) for text in texts]
    lengths = {len(row) for row in encoded}
    if not encoded or len(lengths) != 1 or max(lengths) > CONTEXT:
        raise ValueError("empty, ragged, or over-context text batch")
    return torch.tensor(encoded, dtype=torch.long)


def feature_batch(model: ANCOmegaModel, texts: list[str]) -> tuple[Tensor, Any]:
    tokens = encode_texts(texts)
    _, state, features = model(tokens, return_state=True, return_features=True)
    pooled = F.normalize(features.mean(dim=1), dim=-1)
    return pooled, state


def contrastive_logits(
    model: ANCOmegaModel,
    pairs: list[tuple[int, int]],
    values: list[int],
    query_order: list[int],
    *,
    style: str = "train",
    temperature: float = 0.08,
) -> tuple[Tensor, Tensor]:
    note_texts = [render_note(pair, value, style) for pair, value in zip(pairs, values, strict=True)]
    query_pairs = [pairs[index] for index in query_order]
    query_texts = [render_query(pair, style) for pair in query_pairs]
    notes, _ = feature_batch(model, note_texts)
    queries, _ = feature_batch(model, query_texts)
    pair_to_index = {pair: index for index, pair in enumerate(pairs)}
    targets = torch.tensor([pair_to_index[pair] for pair in query_pairs], dtype=torch.long)
    return queries @ notes.T / temperature, targets


def symmetric_contrastive_loss(logits: Tensor, targets: Tensor) -> Tensor:
    reverse_targets = torch.empty_like(targets)
    reverse_targets[targets] = torch.arange(targets.numel(), dtype=torch.long)
    return 0.5 * (
        F.cross_entropy(logits, targets)
        + F.cross_entropy(logits.T, reverse_targets)
    )


@torch.inference_mode()
def evaluate_archive(
    model: ANCOmegaModel,
    pairs: list[tuple[int, int]],
    *,
    seed: int,
    style: str,
) -> dict[str, float | int]:
    """Evaluate dense cosine and the integrated two-address evidence bank."""
    rng = random.Random(seed)
    values = [rng.randrange(256) for _ in pairs]
    note_texts = [render_note(pair, value, style) for pair, value in zip(pairs, values, strict=True)]
    query_texts = [render_query(pair, style) for pair in pairs]
    note_tokens = [torch.tensor(list(text.encode("ascii")), dtype=torch.long) for text in note_texts]
    note_features, note_state = feature_batch(model, note_texts)
    query_features, query_state = feature_batch(model, query_texts)

    dense_scores = query_features @ note_features.T
    dense_prediction = dense_scores.argmax(dim=-1)
    dense_accuracy = float(dense_prediction.eq(torch.arange(len(pairs))).float().mean())

    bank = ANCEvidenceBank(capacity=len(pairs), max_note_tokens=CONTEXT)
    semantic_only = ANCEvidenceBank(
        capacity=len(pairs), max_note_tokens=CONTEXT,
        semantic_weight=1.0, dynamic_weight=0.0,
    )
    for index, tokens in enumerate(note_tokens):
        semantic = note_features[index]
        fast = note_state.fast_memory[-1][index].reshape(-1)
        slow = note_state.slow_memory[-1][index].reshape(-1)
        bank.write(tokens, semantic, fast, slow, position=index)
        semantic_only.write(tokens, semantic, fast, slow, position=index)

    dual_hits, semantic_hits = [], []
    for index in range(len(pairs)):
        fast = query_state.fast_memory[-1][index].reshape(-1)
        slow = query_state.slow_memory[-1][index].reshape(-1)
        dual_hits.append(bank.retrieve(query_features[index], fast, slow, top_k=1)[0].note_id)
        semantic_hits.append(
            semantic_only.retrieve(query_features[index], fast, slow, top_k=1)[0].note_id,
        )

    dual_accuracy = sum(int(hit == i) for i, hit in enumerate(dual_hits)) / len(pairs)
    semantic_accuracy = sum(int(hit == i) for i, hit in enumerate(semantic_hits)) / len(pairs)

    shuffled_order = list(range(len(pairs)))
    rng.shuffle(shuffled_order)
    shuffled_bank = ANCEvidenceBank(capacity=len(pairs), max_note_tokens=CONTEXT)
    for index, tokens_index in enumerate(shuffled_order):
        fast = note_state.fast_memory[-1][index].reshape(-1)
        slow = note_state.slow_memory[-1][index].reshape(-1)
        shuffled_bank.write(
            note_tokens[tokens_index], note_features[index], fast, slow, position=index,
        )
    shuffled_correct = 0
    for index in range(len(pairs)):
        fast = query_state.fast_memory[-1][index].reshape(-1)
        slow = query_state.slow_memory[-1][index].reshape(-1)
        hit = shuffled_bank.retrieve(query_features[index], fast, slow, top_k=1)[0]
        shuffled_correct += int(shuffled_order[hit.note_id] == index)

    random_correct = sum(int(rng.randrange(len(pairs)) == index) for index in range(len(pairs)))
    return {
        "pairs": len(pairs),
        "dense_cosine_top1": dense_accuracy,
        "evidence_bank_dual_address_top1": dual_accuracy,
        "evidence_bank_semantic_only_top1": semantic_accuracy,
        "shuffled_binding_exact": shuffled_correct / len(pairs),
        "random_top1": random_correct / len(pairs),
        "archive_storage_bytes": bank.estimated_storage_bytes,
        "archive_bytes_per_note": bank.estimated_storage_bytes / len(pairs),
    }


def make_monitor_batch(
    pairs: list[tuple[int, int]], seed: int, batch_size: int,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    rng = random.Random(seed)
    picked = rng.sample(pairs, batch_size)
    values = [rng.randrange(256) for _ in picked]
    query_order = list(range(batch_size))
    rng.shuffle(query_order)
    return picked, values, query_order


def run_seed(seed: int, *, steps: int = 200, batch_size: int = 16) -> dict[str, Any]:
    if steps < 1 or batch_size < 2:
        raise ValueError("steps must be positive and batch_size at least two")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    train_pairs, heldout_pairs = split_pairs()
    model = ANCOmegaModel(candidate(), activation_checkpoint_chunk_size=None)
    if model.count_parameters() != PARAMETERS:
        raise RuntimeError("diagnostic ANC parameter count drifted")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    monitor_pairs, monitor_values, monitor_order = make_monitor_batch(
        train_pairs, seed + 91, batch_size,
    )
    model.eval()
    with torch.inference_mode():
        monitor_before = symmetric_contrastive_loss(
            *contrastive_logits(model, monitor_pairs, monitor_values, monitor_order),
        )
    model.train()
    loss_history: list[float] = []
    started = time.perf_counter()
    for _ in range(steps):
        selected = rng.sample(train_pairs, batch_size)
        values = [rng.randrange(256) for _ in selected]
        query_order = list(range(batch_size))
        rng.shuffle(query_order)
        logits, targets = contrastive_logits(model, selected, values, query_order)
        loss = symmetric_contrastive_loss(logits, targets)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite contrastive loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_history.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    model.eval()
    with torch.inference_mode():
        monitor_after = symmetric_contrastive_loss(
            *contrastive_logits(model, monitor_pairs, monitor_values, monitor_order),
        )
        train_eval = evaluate_archive(model, train_pairs[:64], seed=seed + 201, style="train")
        heldout_eval = evaluate_archive(model, heldout_pairs, seed=seed + 301, style="train")
        shifted_eval = evaluate_archive(model, heldout_pairs, seed=seed + 401, style="shifted")

    return {
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "train_pair_count": len(train_pairs),
        "heldout_pair_count": len(heldout_pairs),
        "parameter_count": model.count_parameters(),
        "initial_monitor_loss": float(monitor_before),
        "final_monitor_loss": float(monitor_after),
        "loss_last_20_mean": statistics.fmean(loss_history[-min(20, len(loss_history)):]),
        "training_seconds": elapsed,
        "train_seen": train_eval,
        "heldout_unseen_compositions": heldout_eval,
        "heldout_template_shift": shifted_eval,
        "evidence_scope": "small_anc_contrastive_address_training_not_100m_pretraining",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be nonempty and unique")
    reports = [
        run_seed(seed, steps=args.steps, batch_size=args.batch_size)
        for seed in args.seeds
    ]

    def average(path: tuple[str, ...]) -> float:
        values = []
        for report in reports:
            value: Any = report
            for key in path:
                value = value[key]
            values.append(float(value))
        return statistics.fmean(values)

    summary = {
        "schema_version": SCHEMA,
        "seeds": reports,
        "mean_monitor_loss_before": average(("initial_monitor_loss",)),
        "mean_monitor_loss_after": average(("final_monitor_loss",)),
        "mean_unseen_bank_top1": average((
            "heldout_unseen_compositions", "evidence_bank_dual_address_top1",
        )),
        "mean_unseen_shuffled_binding": average((
            "heldout_unseen_compositions", "shuffled_binding_exact",
        )),
        "mean_unseen_random_top1": average(("heldout_unseen_compositions", "random_top1")),
        "mean_template_shift_bank_top1": average((
            "heldout_template_shift", "evidence_bank_dual_address_top1",
        )),
        "evidence_scope": "small_anc_contrastive_address_training_not_100m_pretraining",
    }
    rendered = json.dumps(summary, allow_nan=False, sort_keys=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
