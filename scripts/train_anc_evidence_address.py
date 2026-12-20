"""Train and evaluate ANC-native evidence addresses on compositional byte keys.

This is a small CPU research diagnostic. It trains the existing ANC hidden
space with a symmetric contrastive objective; it does not add address
parameters and does not claim natural-language or AGI capability.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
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
        return f"ROW E{entity:02d} KEYS A{attribute:02d} VAL {value:02X}"
    raise ValueError(f"unknown note template: {style}")


def render_query(pair: tuple[int, int], style: str) -> str:
    entity, attribute = pair
    if style == "train":
        return f"FIND E{entity:02d} ATTR A{attribute:02d}"
    if style == "shifted":
        return f"SEEK E{entity:02d} KEYS A{attribute:02d}"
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
    augment_templates: bool = False,
    style_rng: random.Random | None = None,
) -> tuple[Tensor, Tensor]:
    query_pairs = [pairs[index] for index in query_order]
    if augment_templates:
        if style_rng is None:
            raise ValueError("style_rng is required for template augmentation")
        note_styles = [style_rng.choice(("train", "shifted")) for _ in pairs]
        query_styles = [style_rng.choice(("train", "shifted")) for _ in query_pairs]
    else:
        note_styles = [style] * len(pairs)
        query_styles = [style] * len(query_pairs)
    note_texts = [
        render_note(pair, value, note_style)
        for pair, value, note_style in zip(pairs, values, note_styles, strict=True)
    ]
    query_texts = [
        render_query(pair, query_style)
        for pair, query_style in zip(query_pairs, query_styles, strict=True)
    ]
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

    weight_modes = {
        "semantic_only": (1.0, 0.0),
        "semantic_95_dynamic_05": (0.95, 0.05),
        "semantic_90_dynamic_10": (0.90, 0.10),
        "semantic_75_dynamic_25": (0.75, 0.25),
        "balanced": (0.50, 0.50),
    }
    banks = {
        name: ANCEvidenceBank(
            capacity=len(pairs), max_note_tokens=CONTEXT,
            semantic_weight=weights[0], dynamic_weight=weights[1],
        )
        for name, weights in weight_modes.items()
    }
    for index, tokens in enumerate(note_tokens):
        semantic = note_features[index]
        fast = note_state.fast_memory[-1][index].reshape(-1)
        slow = note_state.slow_memory[-1][index].reshape(-1)
        for bank in banks.values():
            bank.write(tokens, semantic, fast, slow, position=index)

    hit_ids: dict[str, list[int]] = {name: [] for name in banks}
    query_times: dict[str, list[float]] = {name: [] for name in banks}
    for index in range(len(pairs)):
        fast = query_state.fast_memory[-1][index].reshape(-1)
        slow = query_state.slow_memory[-1][index].reshape(-1)
        for name, bank in banks.items():
            started = time.perf_counter()
            hit = bank.retrieve(query_features[index], fast, slow, top_k=1)[0]
            query_times[name].append((time.perf_counter() - started) * 1000.0)
            hit_ids[name].append(hit.note_id)

    weight_accuracy = {
        name: sum(int(hit == i) for i, hit in enumerate(hits)) / len(pairs)
        for name, hits in hit_ids.items()
    }
    weight_latency = {}
    for name, values_ms in query_times.items():
        ordered = sorted(values_ms)
        weight_latency[name] = {
            "mean_ms": statistics.fmean(values_ms),
            "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        }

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
    default_dual = weight_accuracy["semantic_75_dynamic_25"]
    return {
        "pairs": len(pairs),
        "dense_cosine_top1": dense_accuracy,
        "evidence_bank_dual_address_top1": default_dual,
        "evidence_bank_semantic_only_top1": weight_accuracy["semantic_only"],
        "address_weight_sweep_top1": weight_accuracy,
        "address_weight_sweep_latency_ms": weight_latency,
        "shuffled_binding_exact": shuffled_correct / len(pairs),
        "random_top1": random_correct / len(pairs),
        "archive_storage_bytes": banks["semantic_only"].estimated_storage_bytes,
        "archive_bytes_per_note": banks["semantic_only"].estimated_storage_bytes / len(pairs),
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


def run_seed(
    seed: int, *, steps: int = 200, batch_size: int = 16,
    augment_templates: bool = False,
) -> dict[str, Any]:
    if steps < 1 or batch_size < 2:
        raise ValueError("steps must be positive and batch_size at least two")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    style_rng = random.Random(seed + 10_001)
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
        logits, targets = contrastive_logits(
            model, selected, values, query_order,
            augment_templates=augment_templates, style_rng=style_rng,
        )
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
        "training_mode": "cross_template_augmentation" if augment_templates else "single_template",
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
    reports = []
    for seed in args.seeds:
        for augment in (False, True):
            reports.append(run_seed(
                seed, steps=args.steps, batch_size=args.batch_size,
                augment_templates=augment,
            ))

    def mean_for(mode: str, path: tuple[str, ...]) -> float:
        values = []
        for report in reports:
            if report["training_mode"] != mode:
                continue
            value: Any = report
            for key in path:
                value = value[key]
            values.append(float(value))
        return statistics.fmean(values)

    modes = {}
    for mode in ("single_template", "cross_template_augmentation"):
        modes[mode] = {
            "mean_monitor_loss_before": mean_for(mode, ("initial_monitor_loss",)),
            "mean_monitor_loss_after": mean_for(mode, ("final_monitor_loss",)),
            "mean_unseen_default_dual_top1": mean_for(
                mode, ("heldout_unseen_compositions", "evidence_bank_dual_address_top1"),
            ),
            "mean_unseen_semantic_only_top1": mean_for(
                mode, ("heldout_unseen_compositions", "evidence_bank_semantic_only_top1"),
            ),
            "mean_template_shift_default_dual_top1": mean_for(
                mode, ("heldout_template_shift", "evidence_bank_dual_address_top1"),
            ),
            "mean_template_shift_semantic_only_top1": mean_for(
                mode, ("heldout_template_shift", "evidence_bank_semantic_only_top1"),
            ),
            "mean_unseen_shuffled_binding": mean_for(
                mode, ("heldout_unseen_compositions", "shuffled_binding_exact"),
            ),
            "mean_unseen_random_top1": mean_for(
                mode, ("heldout_unseen_compositions", "random_top1"),
            ),
        }

    summary = {
        "schema_version": SCHEMA,
        "training_budget": {
            "seeds": args.seeds,
            "steps_per_seed_per_mode": args.steps,
            "batch_size": args.batch_size,
            "matched_initialization_and_pair_streams": True,
        },
        "modes": modes,
        "seeds": reports,
        "evidence_scope": "small_anc_contrastive_address_training_not_100m_pretraining",
    }
    rendered = json.dumps(summary, allow_nan=False, sort_keys=True, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
