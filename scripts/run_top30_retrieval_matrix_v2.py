"""Train and evaluate one candidate on factor-isolated retrieval benchmark v2."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import itertools

import torch
from torch import nn
from torch.nn import functional as F

from agi_ai.architecture_modules import instantiate_candidate
from scripts.compile_architecture_candidates import compile_portfolio
from scripts.generate_architecture_candidates import generate_candidates
from scripts.generate_architecture_candidates_v2 import generate_candidates_v2
from scripts.run_g1_candidate import _set_training_retrieval_index, batch_loss, encode
from scripts.top30_retrieval_dataset_v2 import (
    RetrievalExample,
    build_suite,
    manifest_sha256,
    parse_prompt,
    symbolic_lookup,
    validate_suite,
)

SEEDS = (17, 29, 43)
EVAL_SPLITS = (
    "assignment_ood", "key_id_ood", "key_prefix_ood",
    "unseen_value_ood", "format_ood",
)
COMMON_CONTEXT_LENGTH = 512
POSITIVE_BYTE = ord("P")
NEGATIVE_BYTE = ord("U")


def _configure_determinism() -> None:
    """Fail fast if the selected backend cannot honor deterministic operations."""
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _runtime_fingerprint() -> dict[str, Any]:
    cpu_model = platform.processor() or None
    cpu_flags: list[str] = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        lines = cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines:
            if line.lower().startswith(("model name", "hardware")) and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
        for line in lines:
            if line.lower().startswith("flags") and ":" in line:
                cpu_flags = line.split(":", 1)[1].split()
                break
    return {
        "python": sys.version, "python_implementation": platform.python_implementation(),
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": cpu_model, "cpu_flags": cpu_flags, "torch": torch.__version__,
        "torch_config": torch.__config__.show(), "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_debug_mode": torch.get_deterministic_debug_mode(),
        "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
        "environment": {key: os.environ.get(key) for key in (
            "GITHUB_ACTIONS", "ImageOS", "ImageVersion", "RUNNER_OS", "RUNNER_ARCH",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED",
        )},
    }


def _model_state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        digest.update(bytes(value.reshape(-1).view(torch.uint8).tolist()))
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    """Hash JSON-compatible stage data with canonical key ordering."""
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _catalog(catalog: str) -> list[dict[str, Any]]:
    if catalog == "v1":
        return compile_portfolio(generate_candidates())
    if catalog == "v2":
        return compile_portfolio(generate_candidates_v2())
    raise ValueError("catalog must be v1 or v2")


def _roc_auc(labels: list[int], scores: list[float]) -> float | None:
    positive, negative = sum(labels), len(labels) - sum(labels)
    if not positive or not negative:
        return None
    ordered = sorted(zip(scores, labels, strict=True), key=lambda x: x[0])
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    return (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def _average_precision(labels: list[int], scores: list[float]) -> float | None:
    positive = sum(labels)
    if not positive or positive == len(labels):
        return None
    ordered = sorted(zip(scores, labels, strict=True), key=lambda x: x[0], reverse=True)
    tp = seen = 0
    previous_recall = area = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        group = ordered[index:end]
        tp += sum(label for _, label in group)
        seen += len(group)
        recall = tp / positive
        area += (recall - previous_recall) * (tp / seen)
        previous_recall = recall
        index = end
    return area


def _classification_metrics(
    labels: list[int], scores: list[float], threshold: float
) -> dict[str, float | int | None]:
    if not labels or len(labels) != len(scores):
        raise ValueError("labels and scores must be non-empty and aligned")
    predicted = [int(score >= threshold) for score in scores]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predicted, strict=True))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predicted, strict=True))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predicted, strict=True))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predicted, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    unknown_precision = tn / (tn + fn) if tn + fn else 0.0
    unknown_recall = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_answerable": tp,
        "true_unknown": tn,
        "false_accept": fp,
        "false_unknown": fn,
        "answerable_precision": precision,
        "answerable_recall": recall,
        "answerable_f1": f1,
        "unknown_precision": unknown_precision,
        "unknown_recall": unknown_recall,
        "false_accept_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_unknown_rate": fn / (fn + tp) if fn + tp else 0.0,
        "balanced_accuracy": (recall + unknown_recall) / 2.0,
        "joint_classification_accuracy": (tp + tn) / len(labels),
        "auroc": _roc_auc(labels, scores),
        "auprc": _average_precision(labels, scores),
    }


def _select_threshold(labels: list[int], scores: list[float]) -> dict[str, float]:
    values = sorted(set(scores))
    if not values:
        raise ValueError("validation scores must not be empty")
    candidates = [values[0] - 1.0]
    candidates.extend((a + b) / 2.0 for a, b in itertools.pairwise(values))
    candidates.append(values[-1] + 1.0)
    scored = [
        (float(_classification_metrics(labels, scores, threshold)["balanced_accuracy"]), threshold)
        for threshold in candidates
    ]
    best = max(score for score, _ in scored)
    threshold = max(value for score, value in scored if score == best)
    return {"threshold": threshold, "validation_balanced_accuracy": best}


def _generate_and_score(
    model: nn.Module, prompt: str, device: torch.device, max_new_bytes: int
) -> tuple[str, float, list[int]]:
    input_ids = encode(prompt, device).unsqueeze(0)
    logits = model(input_ids)[0, -1]
    margin = float((logits[POSITIVE_BYTE] - logits[NEGATIVE_BYTE]).detach().cpu())
    output: list[int] = []
    for step in range(max_new_bytes):
        token = int(logits.argmax(dim=-1).item())
        if token == 10:
            break
        output.append(token)
        if step + 1 == max_new_bytes:
            break
        next_token = torch.tensor([[token]], dtype=torch.long, device=device)
        input_ids = torch.cat((input_ids, next_token), dim=1)
        if input_ids.shape[1] >= COMMON_CONTEXT_LENGTH:
            break
        logits = model(input_ids)[0, -1]
    return bytes(output).decode("utf-8", errors="replace"), margin, output


def _target_nll(model: nn.Module, example: RetrievalExample, device: torch.device) -> float:
    prompt = encode(example.prompt, device)
    target = encode(example.target + "\n", device)
    sequence = torch.cat((prompt, target[:-1]))
    if sequence.numel() > COMMON_CONTEXT_LENGTH:
        raise ValueError(f"target sequence exceeds context for {example.sample_id}")
    logits = model(sequence.unsqueeze(0))[0]
    start = prompt.numel() - 1
    return float(F.cross_entropy(logits[start:start + target.numel()], target).detach().cpu())


EVAL_BATCH_SIZE = 16


@torch.no_grad()
def _first_byte_margins_batch(
    model: nn.Module, prompts: list[str], device: torch.device
) -> list[float]:
    """Score first-byte answerability for a right-padded prompt batch."""
    if not prompts:
        return []
    encoded = [encode(prompt, device) for prompt in prompts]
    lengths = torch.tensor([row.numel() for row in encoded], device=device)
    input_ids = torch.zeros(
        (len(encoded), int(lengths.max().item())), dtype=torch.long, device=device
    )
    for index, row in enumerate(encoded):
        input_ids[index, : row.numel()] = row
    logits = model(input_ids)
    rows = torch.arange(len(encoded), device=device)
    last = logits[rows, lengths - 1]
    margins = last[:, POSITIVE_BYTE] - last[:, NEGATIVE_BYTE]
    return [float(value) for value in margins.detach().cpu().tolist()]


@torch.no_grad()
def _generate_and_score_batch(
    model: nn.Module,
    prompts: list[str],
    device: torch.device,
    max_new_bytes: int,
) -> list[tuple[str, float, list[int]]]:
    """Batched greedy byte generation with right-padding and per-row stop states."""
    if not prompts:
        return []
    if max_new_bytes < 1:
        raise ValueError("max_new_bytes must be positive")
    encoded = [encode(prompt, device) for prompt in prompts]
    lengths = torch.tensor([row.numel() for row in encoded], device=device)
    batch_size = len(encoded)
    max_prompt = int(lengths.max().item())
    input_ids = torch.zeros(
        (batch_size, max_prompt + max_new_bytes - 1), dtype=torch.long, device=device
    )
    for index, row in enumerate(encoded):
        input_ids[index, : row.numel()] = row

    outputs: list[list[int]] = [[] for _ in prompts]
    active = torch.ones(batch_size, dtype=torch.bool, device=device)
    logits_all = model(input_ids[:, :max_prompt])
    row_indices = torch.arange(batch_size, device=device)
    positions = lengths - 1
    logits = logits_all[row_indices, positions]
    margins = (
        logits[:, POSITIVE_BYTE] - logits[:, NEGATIVE_BYTE]
    ).detach().cpu().tolist()

    for step in range(max_new_bytes):
        tokens = logits.argmax(dim=-1)
        token_values = tokens.detach().cpu().tolist()
        active_values = active.detach().cpu().tolist()
        for index, (is_active, token) in enumerate(zip(active_values, token_values, strict=True)):
            if is_active and token != 10:
                outputs[index].append(int(token))

        continue_mask = active & tokens.ne(10)
        if step + 1 >= max_new_bytes:
            break
        next_positions = lengths + step
        continue_mask &= next_positions + 1 < COMMON_CONTEXT_LENGTH
        if not bool(continue_mask.any()):
            break

        selected = torch.nonzero(continue_mask, as_tuple=False).flatten()
        input_ids[selected, next_positions[selected]] = tokens[selected]
        active = continue_mask
        current_max = max(
            max_prompt,
            int((next_positions[selected] + 1).max().item()),
        )
        logits_all = model(input_ids[:, :current_max])
        safe_positions = torch.clamp(next_positions, max=current_max - 1)
        logits = logits_all[row_indices, safe_positions]

    return [
        (bytes(row).decode("utf-8", errors="replace"), float(margin), row)
        for row, margin in zip(outputs, margins, strict=True)
    ]


@torch.no_grad()
def _target_nll_batch(
    model: nn.Module,
    examples: list[RetrievalExample],
    device: torch.device,
) -> list[float]:
    """Compute teacher-forced NLL in exact-length batches.

    Some candidate modules have sequence-length-sensitive internal state.
    Grouping only equal-length examples preserves the single-example forward
    contract while still batching prompts that share the same byte length.
    """
    if not examples:
        return []
    sequences: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    starts: list[int] = []
    groups: dict[int, list[int]] = defaultdict(list)
    for index, example in enumerate(examples):
        prompt = encode(example.prompt, device)
        target = encode(example.target + "\n", device)
        sequence = torch.cat((prompt, target[:-1]))
        sequences.append(sequence)
        targets.append(target)
        starts.append(prompt.numel() - 1)
        groups[sequence.numel()].append(index)

    results = [0.0] * len(examples)
    for indices in groups.values():
        input_ids = torch.stack([sequences[index] for index in indices])
        logits = model(input_ids)
        for batch_index, example_index in enumerate(indices):
            target = targets[example_index]
            start = starts[example_index]
            selected = logits[batch_index, start : start + target.numel()]
            results[example_index] = float(
                F.cross_entropy(selected, target).detach().cpu()
            )
    return results

def _position_quartile(index: int, count: int) -> str:
    return f"Q{min(4, int(index * 4 / count) + 1)}"


def _controls(examples: list[RetrievalExample], seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    result = []
    for row in examples:
        facts, _ = parse_prompt(row.prompt)
        random_index = rng.randrange(len(facts))
        result.append({
            "always_unknown": "UNKNOWN",
            "first_fact": f"P00V{facts[0][1]}",
            "random_slot": f"P{random_index:02X}V{facts[random_index][1]}",
            "symbolic_oracle": symbolic_lookup(row),
        })
    return result


def _summarize(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    labels = [int(row["answerable"]) for row in rows]
    scores = [float(row["answerability_margin"]) for row in rows]
    raw_em = sum(row["raw_prediction"] == row["target"] for row in rows)
    gated_em = sum(row["gated_prediction"] == row["target"] for row in rows)
    byte_correct = byte_total = 0
    for row in rows:
        target = str(row["target"]).encode("utf-8")
        prediction = bytes(row["raw_prediction_bytes"])
        byte_correct += sum(a == b for a, b in zip(target, prediction))
        byte_total += max(len(target), len(prediction))
    return {
        **_classification_metrics(labels, scores, threshold),
        "raw_exact_match": raw_em / len(rows),
        "threshold_gated_exact_match": gated_em / len(rows),
        "byte_accuracy": byte_correct / byte_total if byte_total else 0.0,
        "mean_target_nll_nats": statistics.fmean(row["target_nll_nats"] for row in rows),
        "examples": len(rows),
    }


@torch.no_grad()
def _evaluate_split(
    model: nn.Module,
    examples: list[RetrievalExample],
    device: torch.device,
    threshold: float,
    seed: int,
    max_new_bytes: int,
) -> dict[str, Any]:
    model.eval()
    controls = _controls(examples, seed)
    records: list[dict[str, Any]] = []
    for start in range(0, len(examples), EVAL_BATCH_SIZE):
        batch = examples[start : start + EVAL_BATCH_SIZE]
        generated = _generate_and_score_batch(
            model, [row.prompt for row in batch], device, max_new_bytes
        )
        nlls = _target_nll_batch(model, batch, device)
        for offset, (example, (prediction, margin, prediction_bytes), target_nll) in enumerate(
            zip(batch, generated, nlls, strict=True)
        ):
            answerable = example.metadata["answerable"] == "true"
            facts, _ = parse_prompt(example.prompt)
            target_index = int(example.metadata["target_index"])
            records.append({
                "sample_id": example.sample_id,
                "fact_count": int(example.metadata["fact_count"]),
                "target_index": target_index,
                "target_position_quartile": (
                    _position_quartile(target_index, len(facts)) if answerable else "UNKNOWN"
                ),
                "answerable": int(answerable),
                "target": example.target,
                "raw_prediction": prediction,
                "raw_prediction_bytes": prediction_bytes,
                "gated_prediction": prediction if margin >= threshold else "UNKNOWN",
                "answerability_margin": margin,
                "target_nll_nats": target_nll,
                "controls": controls[start + offset],
            })

    by_fact_count: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_position: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_fact_count[str(row["fact_count"])].append(row)
        if row["answerable"]:
            by_position[row["target_position_quartile"]].append(row)

    control_metrics = {}
    for name in ("always_unknown", "first_fact", "random_slot", "symbolic_oracle"):
        correct = sum(row["controls"][name] == row["target"] for row in records)
        control_metrics[name] = {"correct": correct, "total": len(records), "exact_match": correct / len(records)}

    return {
        "metrics": _summarize(records, threshold),
        "by_fact_count": {
            key: _summarize(rows, threshold)
            for key, rows in sorted(by_fact_count.items(), key=lambda item: int(item[0]))
        },
        "answerable_by_target_position_quartile": {
            key: {
                "examples": len(rows),
                "raw_exact_match": sum(row["raw_prediction"] == row["target"] for row in rows) / len(rows),
            }
            for key, rows in sorted(by_position.items())
        },
        "controls": control_metrics,
        "predictions": records,
    }


@torch.no_grad()
def _untrained_random_baseline(
    model: nn.Module,
    suite: dict[str, list[RetrievalExample]],
    device: torch.device,
    max_new_bytes: int,
) -> dict[str, Any]:
    """Measure the randomly initialized model before any optimizer updates."""
    model.eval()
    baseline: dict[str, Any] = {}
    for split in EVAL_SPLITS:
        examples = suite[split]
        labels = [int(row.metadata["answerable"] == "true") for row in examples]
        margins: list[float] = []
        exact = unknown_correct = answerable_correct = 0
        for start in range(0, len(examples), EVAL_BATCH_SIZE):
            batch = examples[start : start + EVAL_BATCH_SIZE]
            generated = _generate_and_score_batch(
                model, [row.prompt for row in batch], device, max_new_bytes
            )
            for example, (prediction, _margin, _raw_bytes) in zip(
                batch, generated, strict=True
            ):
                exact += int(prediction == example.target)
                if example.metadata["answerable"] == "true":
                    answerable_correct += int(prediction == example.target)
                else:
                    unknown_correct += int(prediction == "UNKNOWN")
                margins.append(_margin)
        baseline[split] = {
            "raw_exact_match": exact / len(examples),
            "answerable_exact_match": (
                answerable_correct / sum(labels) if sum(labels) else 0.0
            ),
            "unknown_exact_match": (
                unknown_correct / (len(labels) - sum(labels))
                if len(labels) > sum(labels) else 0.0
            ),
            "untrained_margin_metrics_at_zero": _classification_metrics(
                labels, margins, 0.0
            ),
            "examples": len(examples),
            "threshold_source": "fixed_zero_untrained_reference_not_calibrated",
        }
    return baseline

def run_candidate(
    candidate_id: str,
    catalog: str = "v1",
    seeds: tuple[int, ...] = SEEDS,
    steps: int = 400,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    examples_per_fact_count: int = 24,
    device_name: str = "cpu",
    max_new_bytes: int = 16,
) -> dict[str, Any]:
    _configure_determinism()
    if not candidate_id:
        raise ValueError("candidate_id is required")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in SEEDS for seed in seeds):
        raise ValueError(f"seeds must be a unique non-empty subset of {SEEDS}")
    if min(steps, batch_size, examples_per_fact_count, max_new_bytes) < 1 or learning_rate <= 0:
        raise ValueError("steps, batch size, data size, generation length and learning rate must be positive")
    item = next((x for x in _catalog(catalog) if x["candidate_id"] == candidate_id), None)
    if item is None:
        raise ValueError(f"candidate {candidate_id} not found in catalog {catalog}")
    device = torch.device(device_name)
    runs = []

    for seed in seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        suite = build_suite(seed=seed, examples_per_fact_count=examples_per_fact_count)
        contract = validate_suite(suite)
        dataset_sha = manifest_sha256(suite)
        train = suite["train"]
        max_prompt_bytes = max(
            len(row.prompt.encode("utf-8")) for rows in suite.values() for row in rows
        )
        if max_prompt_bytes > COMMON_CONTEXT_LENGTH:
            raise ValueError(f"dataset prompt length {max_prompt_bytes} exceeds {COMMON_CONTEXT_LENGTH}")

        print(f"[{candidate_id}] seed={seed} building model and untrained baseline", flush=True)
        model = instantiate_candidate(item).to(device)
        actual_parameters = model.trainable_parameter_count()
        native_context = int(model.context_length)
        model.context_length = COMMON_CONTEXT_LENGTH
        _set_training_retrieval_index(model, item, train, device)
        runtime_fingerprint = _runtime_fingerprint()
        initial_model_sha256 = _model_state_sha256(model)
        untrained_baseline = _untrained_random_baseline(
            model, suite, device, max_new_bytes
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        losses: list[float] = []
        sampler_digest = hashlib.sha256()
        loss_digest = hashlib.sha256()
        processed_tokens = 0
        started = time.perf_counter()
        model.train()
        for step in range(steps):
            batch = random.choices(train, k=batch_size)
            sampler_digest.update(str(step).encode("ascii"))
            sampler_digest.update(b"\0")
            for example in batch:
                sampler_digest.update(example.sample_id.encode("utf-8"))
                sampler_digest.update(b"\0")
            loss, token_count = batch_loss(model, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at {candidate_id}/{seed}/{step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            loss_digest.update(struct.pack("<d", loss_value))
            processed_tokens += token_count
        train_seconds = time.perf_counter() - started
        final_model_sha256 = _model_state_sha256(model)
        sampler_sha256 = sampler_digest.hexdigest()
        loss_trace_sha256 = loss_digest.hexdigest()
        training_trace_sha256 = hashlib.sha256(
            (initial_model_sha256 + sampler_sha256 + loss_trace_sha256 + final_model_sha256).encode("ascii")
        ).hexdigest()
        print(f"[{candidate_id}] seed={seed} train complete in {train_seconds:.1f}s; evaluation starts", flush=True)
        model.eval()

        validation_labels = [
            int(row.metadata["answerable"] == "true") for row in suite["validation"]
        ]
        validation_scores: list[float] = []
        for start in range(0, len(suite["validation"]), EVAL_BATCH_SIZE):
            batch = suite["validation"][start : start + EVAL_BATCH_SIZE]
            validation_scores.extend(
                _first_byte_margins_batch(model, [row.prompt for row in batch], device)
            )
        validation = list(zip(validation_labels, validation_scores, strict=True))
        validation_digest_rows = [
            {
                "sample_id": row.sample_id,
                "answerable": label,
                "margin": score,
            }
            for row, (label, score) in zip(
                suite["validation"], validation, strict=True
            )
        ]
        validation_scores_sha256 = _json_sha256(validation_digest_rows)
        selected = _select_threshold(
            [label for label, _ in validation],
            [score for _, score in validation],
        )
        threshold = selected["threshold"]
        validation_metrics = _classification_metrics(
            [label for label, _ in validation],
            [score for _, score in validation],
            threshold,
        )
        threshold_selection_sha256 = _json_sha256({
            "validation_scores_sha256": validation_scores_sha256,
            "selected_threshold": selected,
            "validation_metrics": validation_metrics,
        })
        evaluation = {
            split: _evaluate_split(
                model, suite[split], device, threshold, seed, max_new_bytes
            )
            for split in EVAL_SPLITS
        }
        evaluation_prediction_sha256 = {
            split: _json_sha256(result["predictions"])
            for split, result in evaluation.items()
        }
        evaluation_metrics_sha256 = {
            split: _json_sha256(result["metrics"])
            for split, result in evaluation.items()
        }
        print(f"[{candidate_id}] seed={seed} evaluation complete", flush=True)
        presentations = steps * batch_size
        runs.append({
            "seed": seed,
            "manifest_sha256": dataset_sha,
            "runtime_fingerprint": runtime_fingerprint,
            "reproducibility": {
                "initial_model_state_sha256": initial_model_sha256,
                "sampler_trace_sha256": sampler_sha256,
                "loss_trace_sha256": loss_trace_sha256,
                "final_model_state_sha256": final_model_sha256,
                "training_trace_sha256": training_trace_sha256,
                "validation_scores_sha256": validation_scores_sha256,
                "threshold_selection_sha256": threshold_selection_sha256,
                "evaluation_prediction_sha256": evaluation_prediction_sha256,
                "evaluation_metrics_sha256": evaluation_metrics_sha256,
                "sampled_steps": steps,
                "sampled_presentations": steps * batch_size,
            },
            "dataset_contract": contract,
            "untrained_random_model_baseline": untrained_baseline,
            "threshold_selection": {
                **selected,
                "threshold_source": "mixed_validation_only",
                "validation_examples": len(suite["validation"]),
                "validation_metrics": validation_metrics,
            },
            "protocol": {
                "steps": steps,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "optimizer": "AdamW",
                "gradient_clip_norm": 1.0,
                "context_length_common": COMMON_CONTEXT_LENGTH,
                "context_length_native_profile": native_context,
                "actual_parameter_count": actual_parameters,
                "examples_per_fact_count": examples_per_fact_count,
                "train_unique_examples": len(train),
                "sampled_example_presentations": presentations,
                "mean_presentations_per_unique_example": presentations / len(train),
                "processed_input_tokens": processed_tokens,
                "input_tokens_per_second": processed_tokens / train_seconds if train_seconds else 0.0,
                "train_seconds": train_seconds,
                "first_loss": losses[0],
                "final_loss": losses[-1],
                "mean_last_50_loss": statistics.fmean(losses[-50:]),
                "max_prompt_bytes": max_prompt_bytes,
                "max_new_bytes": max_new_bytes,
            },
            "evaluation": evaluation,
        })
        del model, optimizer

    aggregate = {}
    for split in EVAL_SPLITS:
        for metric in ("raw_exact_match", "threshold_gated_exact_match", "balanced_accuracy"):
            values = [float(run["evaluation"][split]["metrics"][metric]) for run in runs]
            aggregate.setdefault(split, {})[metric + "_mean"] = statistics.fmean(values)
            aggregate[split][metric + "_population_sd"] = (
                statistics.pstdev(values) if len(values) > 1 else 0.0
            )

    return {
        "schema_version": "top30-retrieval-matrix-v2",
        "status": "COMPLETED",
        "candidate_id": candidate_id,
        "catalog": catalog,
        "family": item["family"],
        "parameter_target": int(item["parameter_target"]),
        "compiled_parameter_count": int(item["compiled_graph"]["parameter_count"]),
        "actual_parameter_count": int(runs[0]["protocol"]["actual_parameter_count"]),
        "seeds": list(seeds),
        "steps_per_seed": steps,
        "examples_per_fact_count": examples_per_fact_count,
        "aggregate": aggregate,
        "runs": runs,
        "warning": (
            "Synthetic retrieval diagnostic only. Thresholds are selected on mixed validation "
            "data; no natural-language or AGI capability is established."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--catalog", choices=("v1", "v2"), default="v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--examples-per-fact-count", type=int, default=24)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-bytes", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_candidate(
        candidate_id=args.candidate_id,
        catalog=args.catalog,
        seeds=tuple(args.seeds),
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        examples_per_fact_count=args.examples_per_fact_count,
        device_name=args.device,
        max_new_bytes=args.max_new_bytes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_id": result["candidate_id"],
        "aggregate": result["aggregate"],
        "output": str(args.output),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
