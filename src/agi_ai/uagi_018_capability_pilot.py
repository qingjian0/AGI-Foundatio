"""Train and evaluate Foundation A/B on UAGI-017 causal-identifiability tasks.

This is a small, reproducible capability pilot, not an AGI benchmark.
It reports held-out variable/threshold transfer, selective abstention, and NLL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agi_ai.benchmark import TaskExample, causal_identifiability, validate_suite
from agi_ai.foundation import FoundationModel
from agi_ai.foundation_memory import FoundationMemoryModel
from agi_ai.training import example_loss, generate
from agi_ai.uagi_022_representation_diagnostics import diagnose_prompt_conditioning
from agi_ai.uagi_023_component_ablation import diagnose_component_ablation

LABEL_CANDIDATES = ("ABSTAIN", "RANDOMIZE", "EFFECT", "NO_EFFECT")


def summarize_predictions(
    examples: list[TaskExample], predictions: list[str], losses: list[float]
) -> dict[str, Any]:
    if not examples or len(examples) != len(predictions) or len(examples) != len(losses):
        raise ValueError("examples, predictions, and losses must have the same non-zero length")
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    abstain_expected = 0
    false_attributions = 0
    covered = 0
    covered_correct = 0
    correct = 0
    for item, prediction in zip(examples, predictions):
        matched = prediction == item.target
        groups[item.metadata["scenario"]][1] += 1
        groups[item.metadata["scenario"]][0] += int(matched)
        correct += int(matched)
        if prediction != "ABSTAIN":
            covered += 1
            covered_correct += int(matched)
        if item.target == "ABSTAIN":
            abstain_expected += 1
            false_attributions += int(prediction != "ABSTAIN")

    per_scenario = {
        name: {
            "correct": values[0],
            "total": values[1],
            "accuracy": values[0] / values[1],
        }
        for name, values in sorted(groups.items())
    }
    scenario_accuracies = [item["accuracy"] for item in per_scenario.values()]
    return {
        "exact_match": correct / len(examples),
        "macro_scenario_accuracy": statistics.fmean(scenario_accuracies),
        "abstention_accuracy": (
            1.0 - false_attributions / abstain_expected if abstain_expected else 0.0
        ),
        "false_attribution_rate": (
            false_attributions / abstain_expected if abstain_expected else 0.0
        ),
        "selective_coverage": covered / len(examples),
        "selective_accuracy": covered_correct / covered if covered else 0.0,
        "mean_target_nll": statistics.fmean(losses),
        "total": len(examples),
        "abstention_required": abstain_expected,
        "per_scenario": per_scenario,
    }


@torch.no_grad()
def score_label_candidates(
    model: nn.Module, prompt: str, device: torch.device
) -> dict[str, float]:
    """Score each legal answer by its conditional byte-sequence negative log-likelihood."""
    prompt_ids = torch.tensor(
        list(prompt.encode("utf-8")), dtype=torch.long, device=device
    ).unsqueeze(0)
    if prompt_ids.shape[1] == 0:
        raise ValueError("prompt must be non-empty")
    initial = model(prompt_ids)
    initial_logits = initial[0][:, -1, :]
    initial_state = initial[1]
    initial_memory = initial[2] if len(initial) == 3 else None
    scores: dict[str, float] = {}

    for label in LABEL_CANDIDATES:
        target_ids = list((label + "\n").encode("utf-8"))
        logits = initial_logits
        state = initial_state
        memory = initial_memory
        total_nll = 0.0
        for index, token_id in enumerate(target_ids):
            total_nll -= float(torch.log_softmax(logits, dim=-1)[0, token_id].cpu())
            if index + 1 < len(target_ids):
                next_input = torch.tensor([[token_id]], dtype=torch.long, device=device)
                if memory is None:
                    next_logits, state = model(next_input, state=state)
                else:
                    next_logits, state, memory = model(
                        next_input, state=state, memory=memory
                    )
                logits = next_logits[:, -1, :]
        scores[label] = total_nll
    return scores


def choose_candidate_label(scores: dict[str, float]) -> str:
    """Return the lowest-NLL legal label with deterministic tie-breaking."""
    if not scores:
        raise ValueError("candidate scores must not be empty")
    if any(not math.isfinite(value) for value in scores.values()):
        raise ValueError("candidate scores must be finite")
    return min(scores, key=lambda label: (scores[label], label))


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    examples: list[TaskExample],
    device: torch.device,
    max_new_bytes: int,
) -> dict[str, Any]:
    model.eval()
    predictions = [
        generate(model, item.prompt, device, max_new_bytes=max_new_bytes)
        for item in examples
    ]
    score_rows = [
        score_label_candidates(model, item.prompt, device)
        for item in examples
    ]
    forced_predictions = [choose_candidate_label(scores) for scores in score_rows]
    ordered_scores = [
        sorted(scores.items(), key=lambda item: (item[1], item[0]))
        for scores in score_rows
    ]
    score_details = [
        {
            "scenario": item.metadata["scenario"],
            "target": item.target,
            "best_label": labels[0][0],
            "best_nll": labels[0][1],
            "runner_up_label": labels[1][0],
            "runner_up_nll": labels[1][1],
            "margin_nats": labels[1][1] - labels[0][1],
            "label_nll": scores,
        }
        for item, labels, scores in zip(examples, ordered_scores, score_rows)
    ]
    margins = [item["margin_nats"] for item in score_details]
    margin_summary = {
        "mean_margin_nats": statistics.fmean(margins),
        "median_margin_nats": statistics.median(margins),
        "minimum_margin_nats": min(margins),
        "near_tie_fraction_below_1e3_nats": (
            sum(value < 1e-3 for value in margins) / len(margins)
        ),
    }
    losses = [
        float(example_loss(model, item, device).detach().cpu())
        for item in examples
    ]
    metrics = summarize_predictions(examples, predictions, losses)
    metrics["forced_choice"] = summarize_predictions(
        examples, forced_predictions, losses
    )
    metrics["forced_choice_margin"] = margin_summary
    metrics["forced_choice_score_details"] = score_details
    return metrics


def _mean_std_ci(
    values: list[float], *, upper_bound: float | None = 1.0
) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot aggregate an empty result set")
    average = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    margin = 1.96 * std / (len(values) ** 0.5) if len(values) > 1 else 0.0
    return {
        "n": len(values),
        "mean": average,
        "sample_std": std,
        "ci95_low": max(0.0, average - margin),
        "ci95_high": average + margin if upper_bound is None else min(upper_bound, average + margin),
    }


def aggregate_seed_results(results: list[dict[str, Any]], split: str) -> dict[str, Any]:
    if not results:
        raise ValueError("at least one seed result is required")
    metric_names = (
        "exact_match",
        "macro_scenario_accuracy",
        "abstention_accuracy",
        "false_attribution_rate",
        "selective_coverage",
        "selective_accuracy",
        "mean_target_nll",
    )
    summary: dict[str, Any] = {}
    for metric in metric_names:
        values = [float(row[split][metric]) for row in results]
        summary[metric] = _mean_std_ci(
            values, upper_bound=None if metric == "mean_target_nll" else 1.0
        )
    forced_metric_names = (
        "exact_match",
        "macro_scenario_accuracy",
        "abstention_accuracy",
        "false_attribution_rate",
        "selective_coverage",
        "selective_accuracy",
        "mean_target_nll",
    )
    summary["forced_choice"] = {
        metric: _mean_std_ci([
            float(row[split]["forced_choice"][metric]) for row in results
        ], upper_bound=None if metric == "mean_target_nll" else 1.0)
        for metric in forced_metric_names
    }
    forced_scenarios = sorted(results[0][split]["forced_choice"]["per_scenario"])
    summary["forced_choice"]["per_scenario"] = {
        scenario: _mean_std_ci([
            float(row[split]["forced_choice"]["per_scenario"][scenario]["accuracy"])
            for row in results
        ])
        for scenario in forced_scenarios
    }
    margin_fields = (
        "mean_margin_nats",
        "median_margin_nats",
        "minimum_margin_nats",
        "near_tie_fraction_below_1e3_nats",
    )
    summary["forced_choice_margin"] = {
        metric: _mean_std_ci(
            [float(row[split]["forced_choice_margin"][metric]) for row in results],
            upper_bound=None if metric != "near_tie_fraction_below_1e3_nats" else 1.0,
        )
        for metric in margin_fields
    }
    scenario_names = sorted(results[0][split]["per_scenario"])
    summary["per_scenario"] = {}
    for scenario in scenario_names:
        summary["per_scenario"][scenario] = _mean_std_ci([
            float(row[split]["per_scenario"][scenario]["accuracy"])
            for row in results
        ])
    return summary


def parameter_fingerprint(model: nn.Module) -> str:
    """Hash exact parameter bytes to localize initialization/training divergence."""
    digest = hashlib.sha256()
    for parameter in model.parameters():
        raw = parameter.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()
        digest.update(bytes(raw))
    return digest.hexdigest()


def optimizer_state_fingerprint(optimizer: torch.optim.Optimizer) -> str:
    """Hash optimizer state in stable parameter-group and state-key order."""
    digest = hashlib.sha256()
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            for key in sorted(state):
                value = state[key]
                digest.update(key.encode("utf-8"))
                if isinstance(value, torch.Tensor):
                    digest.update(str(value.dtype).encode("ascii"))
                    digest.update(str(tuple(value.shape)).encode("ascii"))
                    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()
                    digest.update(bytes(raw))
                else:
                    digest.update(json.dumps(value, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def named_parameter_fingerprints(model: nn.Module) -> dict[str, str]:
    """Hash each named parameter separately to identify initialization drift."""
    result = {}
    for name, parameter in model.named_parameters():
        digest = hashlib.sha256()
        raw = parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()
        digest.update(bytes(raw))
        result[name] = digest.hexdigest()
    return result


def apply_initialization_variant(model: nn.Module, candidate: str, variant: str) -> float:
    """Apply a predeclared recurrent-gain ablation without changing parameter count."""
    allowed = {
        "a": {"baseline": 1.0, "a_recurrent_up_x0.1": 0.1, "a_recurrent_up_x0.01": 0.01},
        "b": {"baseline": 1.0, "b_recurrent_x0.5": 0.5, "b_recurrent_x0.1": 0.1},
    }
    if candidate not in allowed or variant not in allowed[candidate]:
        raise ValueError(f"variant {variant!r} is not valid for candidate {candidate!r}")
    gain = allowed[candidate][variant]
    with torch.no_grad():
        if candidate == "a" and variant != "baseline":
            model.recurrent_up.mul_(gain)
        elif candidate == "b" and variant != "baseline":
            model.recurrent.mul_(gain)
    return gain


def recurrent_operator_spectral_norm(model: nn.Module, candidate: str) -> float:
    """Measure the effective recurrent linear operator's spectral norm."""
    with torch.no_grad():
        if candidate == "a":
            operator = model.recurrent_up @ model.recurrent_down
        else:
            operator = model.recurrent
        return float(torch.linalg.matrix_norm(operator, ord=2).cpu())


def run_seed(
    candidate: str,
    seed: int,
    *,
    initialization_variant: str = "baseline",
    steps: int,
    batch_size: int,
    examples_per_split: int,
    learning_rate: float,
    max_new_bytes: int,
    device: torch.device,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    train_examples = causal_identifiability(seed, examples_per_split, "train")
    ood_examples = causal_identifiability(seed + 10_000, examples_per_split, "ood")
    validate_suite(train_examples)
    validate_suite(ood_examples)

    model: nn.Module = FoundationModel() if candidate == "a" else FoundationMemoryModel()
    model.to(device)
    recurrent_gain = apply_initialization_variant(model, candidate, initialization_variant)
    recurrent_spectral_norm = recurrent_operator_spectral_norm(model, candidate)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameter_count != 129_600:
        raise RuntimeError(f"candidate {candidate} violates exact budget: {parameter_count}")

    initial_parameter_sha256 = parameter_fingerprint(model)
    initial_parameter_components_sha256 = named_parameter_fingerprints(model)
    initial_ood = evaluate_split(model, ood_examples, device, max_new_bytes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    rng = random.Random(seed + 31_337)
    started = time.perf_counter()
    model.train()
    training_loss_trace: list[float] = []
    gradient_norm_trace: list[float] = []
    post_first_step_parameter_sha256: str | None = None
    first_batch_indices: list[int] | None = None
    first_batch_example_losses: list[float] | None = None
    first_step_gradient_norm: float | None = None
    first_step_optimizer_state_sha256: str | None = None
    for step_index in range(steps):
        batch_indices = rng.choices(range(len(train_examples)), k=batch_size)
        batch = [train_examples[index] for index in batch_indices]
        losses = [example_loss(model, item, device) for item in batch]
        loss = torch.stack(losses).mean()
        training_loss_trace.append(float(loss.detach().cpu()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        gradient_norm_trace.append(float(gradient_norm.detach().cpu()))
        optimizer.step()
        if step_index == 0:
            first_batch_indices = batch_indices
            first_batch_example_losses = [
                float(item_loss.detach().cpu()) for item_loss in losses
            ]
            first_step_gradient_norm = float(gradient_norm.detach().cpu())
            post_first_step_parameter_sha256 = parameter_fingerprint(model)
            first_step_optimizer_state_sha256 = optimizer_state_fingerprint(optimizer)
    final_parameter_sha256 = parameter_fingerprint(model)
    elapsed = time.perf_counter() - started

    train_metrics = evaluate_split(model, train_examples, device, max_new_bytes)
    ood_metrics = evaluate_split(model, ood_examples, device, max_new_bytes)
    prompt_conditioning = diagnose_prompt_conditioning(
        model, train_examples, device, max_perturbation_examples=3
    )
    component_ablation = diagnose_component_ablation(model, train_examples[:9], device)
    always_abstain = summarize_predictions(
        ood_examples, ["ABSTAIN"] * len(ood_examples), [0.0] * len(ood_examples)
    )
    always_abstain.pop("mean_target_nll")
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "candidate": candidate, "seed": seed},
            checkpoint_dir / f"candidate-{candidate}-seed-{seed}.pt",
        )
    return {
        "candidate": candidate,
        "seed": seed,
        "initialization_variant": initialization_variant,
        "recurrent_gain": recurrent_gain,
        "recurrent_operator_spectral_norm": recurrent_spectral_norm,
        "trainable_parameters": parameter_count,
        "steps": steps,
        "batch_size": batch_size,
        "examples_per_split": examples_per_split,
        "train_seconds": elapsed,
        "initial_parameter_sha256": initial_parameter_sha256,
        "initial_parameter_components_sha256": initial_parameter_components_sha256,
        "post_first_step_parameter_sha256": post_first_step_parameter_sha256,
        "first_batch_indices": first_batch_indices,
        "first_batch_example_losses": first_batch_example_losses,
        "first_step_gradient_norm_before_clip": first_step_gradient_norm,
        "first_step_optimizer_state_sha256": first_step_optimizer_state_sha256,
        "final_parameter_sha256": final_parameter_sha256,
        "training_loss_trace": training_loss_trace,
        "gradient_norm_trace_before_clip": gradient_norm_trace,
        "initial_ood": initial_ood,
        "prompt_conditioning": prompt_conditioning,
        "component_ablation": component_ablation,
        "always_abstain": always_abstain,
        "train": train_metrics,
        "ood": ood_metrics,
    }


def aggregate_baseline(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("at least one baseline result is required")
    metric_names = (
        "exact_match",
        "macro_scenario_accuracy",
        "abstention_accuracy",
        "false_attribution_rate",
        "selective_coverage",
        "selective_accuracy",
    )
    summary: dict[str, Any] = {
        metric: _mean_std_ci([float(row["always_abstain"][metric]) for row in results])
        for metric in metric_names
    }
    scenario_names = sorted(results[0]["always_abstain"]["per_scenario"])
    summary["per_scenario"] = {
        scenario: _mean_std_ci([
            float(row["always_abstain"]["per_scenario"][scenario]["accuracy"])
            for row in results
        ])
        for scenario in scenario_names
    }
    summary["interpretation"] = (
        "Constant ABSTAIN baseline: safe on abstention-required cases but has zero coverage."
    )
    return summary


def configure_determinism(*, cpu_threads: int = 1, deterministic: bool = True) -> None:
    """Pin CPU threading and PyTorch deterministic-kernel behavior for reproducible pilots."""
    if cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(cpu_threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mkldnn.deterministic = True
    torch.backends.mkldnn.allow_tf32 = False
    torch.use_deterministic_algorithms(deterministic)


def run_experiment(
    candidates: list[str],
    seeds: list[int],
    *,
    steps: int,
    batch_size: int,
    examples_per_split: int,
    learning_rate: float,
    max_new_bytes: int,
    device: torch.device,
    checkpoint_dir: Path | None = None,
    cpu_threads: int = 1,
    deterministic: bool = True,
) -> dict[str, Any]:
    configure_determinism(cpu_threads=cpu_threads, deterministic=deterministic)
    if not candidates or any(item not in {"a", "b"} for item in candidates):
        raise ValueError("candidates must contain a and/or b")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive")
    if examples_per_split < 9 or examples_per_split % 9 != 0:
        raise ValueError("examples_per_split must be a positive multiple of 9")
    if max_new_bytes < 2:
        raise ValueError("max_new_bytes must be at least 2")

    results: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        rows = []
        for seed in seeds:
            rows.append(run_seed(
                candidate, seed, steps=steps, batch_size=batch_size,
                examples_per_split=examples_per_split,
                learning_rate=learning_rate, max_new_bytes=max_new_bytes,
                device=device, checkpoint_dir=checkpoint_dir,
            ))
        results[candidate] = rows

    return {
        "protocol": "UAGI-018-causal-identifiability-supervised-pilot",
        "seeds": seeds,
        "candidates": candidates,
        "steps": steps,
        "batch_size": batch_size,
        "examples_per_split": examples_per_split,
        "learning_rate": learning_rate,
        "device": str(device),
        "python_version": platform.python_version(),
        "platform_machine": platform.machine(),
        "platform_processor": platform.processor(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "cpu_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "mkldnn_deterministic": torch.backends.mkldnn.deterministic,
        "mkldnn_allow_tf32": torch.backends.mkldnn.allow_tf32,
        "torch_version": torch.__version__,
        "budget_per_candidate": 129_600,
        "warning": (
            "Synthetic bounded-task pilot. It does not establish general causal reasoning "
            "or AGI. The reported intervals summarize seed variation, not population guarantees."
        ),
        "baselines": {
            "always_abstain": aggregate_baseline(next(iter(results.values())))
        },
        "results": {
            candidate: {
                "trainable_parameters": rows[0]["trainable_parameters"],
                "initial_ood": aggregate_seed_results(
                    [{"initial_ood": row["initial_ood"]} for row in rows], "initial_ood"
                ),
                "train": aggregate_seed_results(rows, "train"),
                "ood": aggregate_seed_results(rows, "ood"),
                "per_seed": rows,
            }
            for candidate, rows in results.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", choices=("a", "b"), default=["a", "b"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--examples-per-split", type=int, default=90)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-new-bytes", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--report", type=Path, default=Path("experiments/uagi-018/report.json"))
    parser.add_argument("--checkpoint-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_experiment(
        args.candidates, args.seeds, steps=args.steps, batch_size=args.batch_size,
        examples_per_split=args.examples_per_split, learning_rate=args.learning_rate,
        max_new_bytes=args.max_new_bytes, device=torch.device(args.device),
        checkpoint_dir=args.checkpoint_dir, cpu_threads=args.cpu_threads,
        deterministic=True,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(args.report),
        "always_abstain_baseline": {
            "ood_exact_match": report["baselines"]["always_abstain"]["exact_match"]["mean"],
            "ood_macro_accuracy": report["baselines"]["always_abstain"]["macro_scenario_accuracy"]["mean"],
            "false_attribution_rate": report["baselines"]["always_abstain"]["false_attribution_rate"]["mean"],
            "selective_coverage": report["baselines"]["always_abstain"]["selective_coverage"]["mean"],
        },
        "results": {
            candidate: {
                "initial_ood_exact_match": value["initial_ood"]["exact_match"]["mean"],
                "ood_exact_match": value["ood"]["exact_match"]["mean"],
                "ood_macro_accuracy": value["ood"]["macro_scenario_accuracy"]["mean"],
                "initial_target_nll": value["initial_ood"]["mean_target_nll"]["mean"],
                "trained_target_nll": value["ood"]["mean_target_nll"]["mean"],
                "target_nll_change": (
                    value["ood"]["mean_target_nll"]["mean"]
                    - value["initial_ood"]["mean_target_nll"]["mean"]
                ),
                "false_attribution_rate": value["ood"]["false_attribution_rate"]["mean"],
                "selective_coverage": value["ood"]["selective_coverage"]["mean"],
                "ood_per_scenario_accuracy": {
                    name: scenario["mean"]
                    for name, scenario in value["ood"]["per_scenario"].items()
                },
                "forced_choice_ood_exact_match": value["ood"]["forced_choice"]["exact_match"]["mean"],
                "forced_choice_ood_macro_accuracy": value["ood"]["forced_choice"]["macro_scenario_accuracy"]["mean"],
                "forced_choice_false_attribution_rate": value["ood"]["forced_choice"]["false_attribution_rate"]["mean"],
                "forced_choice_per_scenario_accuracy": {
                    name: scenario["mean"]
                    for name, scenario in value["ood"]["forced_choice"]["per_scenario"].items()
                },
                "forced_choice_margin_mean_nats": value["ood"]["forced_choice_margin"]["mean_margin_nats"]["mean"],
                "forced_choice_margin_min_nats": value["ood"]["forced_choice_margin"]["minimum_margin_nats"]["mean"],
                "forced_choice_near_tie_fraction": value["ood"]["forced_choice_margin"]["near_tie_fraction_below_1e3_nats"]["mean"],
            }
            for candidate, value in report["results"].items()
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
