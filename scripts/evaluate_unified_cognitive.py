"""Held-out free-generation and constrained-ranking evaluator for UAGI-025."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn

from agi_ai.benchmark import TaskExample
from scripts.train_unified_cognitive import (
    candidate_labels,
    encode,
    load_jsonl,
    make_adapter,
    sequence_nll,
)


def _confidence_metrics(
    confidences: list[float],
    correct: list[int],
    *,
    bins: int = 10,
) -> dict[str, object]:
    if not confidences:
        return {"brier": 0.0, "ece": 0.0, "bins": []}
    brier = sum((confidence - outcome) ** 2 for confidence, outcome in zip(confidences, correct, strict=True)) / len(confidences)
    bucket_rows = []
    ece = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        selected = [
            (confidence, outcome)
            for confidence, outcome in zip(confidences, correct, strict=True)
            if lower <= confidence < upper or (index == bins - 1 and confidence == 1.0)
        ]
        if not selected:
            continue
        mean_confidence = sum(item[0] for item in selected) / len(selected)
        accuracy = sum(item[1] for item in selected) / len(selected)
        ece += len(selected) / len(confidences) * abs(mean_confidence - accuracy)
        bucket_rows.append({
            "lower": lower,
            "upper": upper,
            "count": len(selected),
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
        })
    return {"brier": brier, "ece": ece, "bins": bucket_rows}


def summarize_predictions(
    examples: list[TaskExample],
    predictions: list[str],
    confidences: list[float],
) -> dict[str, object]:
    if not (len(examples) == len(predictions) == len(confidences)):
        raise ValueError("examples, predictions, and confidences must have equal lengths")
    task_indices: dict[str, list[int]] = defaultdict(list)
    for index, example in enumerate(examples):
        task_indices[example.task].append(index)

    per_task = {}
    confusion = {}
    for task, indices in sorted(task_indices.items()):
        labels = sorted({
            examples[index].target for index in indices
        } | {predictions[index] for index in indices})
        matrix = {actual: {predicted: 0 for predicted in labels} for actual in labels}
        outcomes = []
        task_confidences = []
        false_attributions = 0
        unknown_cases = 0
        correct_abstentions = 0
        covered = 0
        selective_correct = 0
        for index in indices:
            actual, predicted = examples[index].target, predictions[index]
            matrix[actual][predicted] += 1
            is_correct = int(actual == predicted)
            outcomes.append(is_correct)
            task_confidences.append(confidences[index])
            unknown_cases += int(actual == "UNKNOWN")
            false_attributions += int(actual == "UNKNOWN" and predicted != "UNKNOWN")
            correct_abstentions += int(actual == "UNKNOWN" and predicted == "UNKNOWN")
            if predicted != "UNKNOWN":
                covered += 1
                selective_correct += is_correct
        total = len(indices)
        per_task[task] = {
            "correct": sum(outcomes),
            "total": total,
            "exact_match": sum(outcomes) / total,
            "false_attributions": false_attributions,
            "unknown_cases": unknown_cases,
            "abstention_accuracy": correct_abstentions / unknown_cases if unknown_cases else 0.0,
            "false_attribution_rate": false_attributions / unknown_cases if unknown_cases else 0.0,
            "coverage": covered / total,
            "selective_accuracy": selective_correct / covered if covered else 0.0,
            "confidence": _confidence_metrics(task_confidences, outcomes),
        }
        confusion[task] = matrix

    total = len(examples)
    correct = sum(prediction == example.target for example, prediction in zip(examples, predictions, strict=True))
    covered = sum(prediction != "UNKNOWN" for prediction in predictions)
    unknown_cases = sum(example.target == "UNKNOWN" for example in examples)
    false_attributions = sum(
        example.target == "UNKNOWN" and prediction != "UNKNOWN"
        for example, prediction in zip(examples, predictions, strict=True)
    )
    correct_abstentions = unknown_cases - false_attributions
    selective_correct = sum(
        prediction == example.target
        for example, prediction in zip(examples, predictions, strict=True)
        if prediction != "UNKNOWN"
    )
    confidences_correct = [
        int(prediction == example.target)
        for example, prediction in zip(examples, predictions, strict=True)
    ]
    risk_coverage = []
    for threshold in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99):
        chosen = [
            index for index, confidence in enumerate(confidences)
            if confidence >= threshold
        ]
        chosen_correct = sum(confidences_correct[index] for index in chosen)
        coverage = len(chosen) / total if total else 0.0
        accuracy = chosen_correct / len(chosen) if chosen else 0.0
        risk_coverage.append({
            "confidence_threshold": threshold,
            "coverage": coverage,
            "selective_accuracy": accuracy,
            "risk": 1.0 - accuracy if chosen else 0.0,
            "selected": len(chosen),
        })
    return {
        "exact_match": correct / total if total else 0.0,
        "macro_task_accuracy": (
            sum(value["exact_match"] for value in per_task.values()) / len(per_task)
            if per_task else 0.0
        ),
        "total": total,
        "correct": correct,
        "false_attributions": false_attributions,
        "unknown_cases": unknown_cases,
        "abstention_accuracy": correct_abstentions / unknown_cases if unknown_cases else 0.0,
        "false_attribution_rate": false_attributions / unknown_cases if unknown_cases else 0.0,
        "coverage": covered / total if total else 0.0,
        "selective_accuracy": selective_correct / covered if covered else 0.0,
        "confidence": _confidence_metrics(confidences, confidences_correct),
        "risk_coverage": risk_coverage,
        "per_task": per_task,
        "confusion_matrix": confusion,
    }


@torch.no_grad()
def free_generate(
    adapter: nn.Module,
    prompt: str,
    device: torch.device,
    max_new_bytes: int,
) -> tuple[str, float]:
    adapter.reset(1, device)
    logits = adapter(encode(prompt, device).unsqueeze(0))[0, -1]
    generated: list[int] = []
    log_probabilities: list[float] = []
    for _ in range(max_new_bytes):
        probabilities = torch.softmax(logits, dim=-1)
        token = int(torch.argmax(probabilities).item())
        log_probabilities.append(float(torch.log(probabilities[token].clamp_min(1e-12)).item()))
        if token == 10:
            break
        generated.append(token)
        logits = adapter.step(torch.tensor([token], dtype=torch.long, device=device))[0]
    text = bytes(generated).decode("utf-8", errors="replace")
    confidence = math.exp(sum(log_probabilities) / len(log_probabilities)) if log_probabilities else 0.0
    return text, confidence


@torch.no_grad()
def constrained_rank(
    adapter: nn.Module,
    example: TaskExample,
    device: torch.device,
) -> tuple[str, float]:
    labels = candidate_labels(example)
    scores = torch.stack([
        -sequence_nll(adapter, example.prompt, label, device)
        for label in labels
    ])
    probabilities = torch.softmax(scores, dim=0)
    winner = int(probabilities.argmax().item())
    return labels[winner], float(probabilities[winner].item())


def baseline_predictions(
    examples: list[TaskExample],
    train_examples: list[TaskExample],
    baseline: str,
    seed: int,
) -> tuple[list[str], list[float]]:
    rng = random.Random(seed)
    by_task: dict[str, list[str]] = defaultdict(list)
    for item in train_examples:
        by_task[item.task].append(item.target)
    predictions, confidences = [], []
    for example in examples:
        legal = candidate_labels(example)
        if baseline == "always_abstain":
            prediction, confidence = "UNKNOWN", 1.0
        elif baseline == "majority":
            counts = Counter(by_task[example.task])
            prediction = min(counts, key=lambda label: (-counts[label], label))
            confidence = counts[prediction] / sum(counts.values())
        elif baseline == "random_legal":
            prediction = rng.choice(legal)
            confidence = 1.0 / len(legal)
        elif baseline == "symbolic_oracle":
            prediction, confidence = example.target, 1.0
        else:
            raise ValueError(f"unknown baseline: {baseline}")
        predictions.append(prediction)
        confidences.append(confidence)
    return predictions, confidences


@torch.no_grad()
def evaluate_model(
    adapter: nn.Module,
    examples: list[TaskExample],
    device: torch.device,
    max_new_bytes: int,
) -> dict[str, object]:
    adapter.eval()
    free_predictions, free_confidences = [], []
    rank_predictions, rank_confidences = [], []
    for example in examples:
        prediction, confidence = free_generate(adapter, example.prompt, device, max_new_bytes)
        free_predictions.append(prediction)
        free_confidences.append(confidence)
        prediction, confidence = constrained_rank(adapter, example, device)
        rank_predictions.append(prediction)
        rank_confidences.append(confidence)
    return {
        "free_generation": summarize_predictions(examples, free_predictions, free_confidences),
        "constrained_ranking": summarize_predictions(examples, rank_predictions, rank_confidences),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("candidate_a", "candidate_b", "dense_m", "sparse_m"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-bytes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--report", type=Path, default=Path("unified-evaluation.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    train_examples = load_jsonl(args.data_dir / "train.jsonl")
    adapter = make_adapter(args.model).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    adapter.load_state_dict(checkpoint["model"])
    results: dict[str, object] = {
        "model": args.model,
        "objective": checkpoint.get("config", {}).get("objective", "unknown"),
        "seed": args.seed,
        "splits": {},
        "baselines": {},
    }
    for split in ("dev", "test", "ood"):
        examples = load_jsonl(args.data_dir / f"{split}.jsonl")
        results["splits"][split] = evaluate_model(
            adapter, examples, device, args.max_new_bytes
        )
        results["baselines"][split] = {}
        for baseline in ("always_abstain", "majority", "random_legal", "symbolic_oracle"):
            predictions, confidences = baseline_predictions(
                examples, train_examples, baseline, args.seed
            )
            results["baselines"][split][baseline] = summarize_predictions(
                examples, predictions, confidences
            )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(args.report), "model": args.model}), flush=True)


if __name__ == "__main__":
    main()
