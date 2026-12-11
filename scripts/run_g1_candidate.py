"""Run one deterministic G1 low-budget screen for a compiled architecture candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from agi_ai.architecture_modules import instantiate_candidate
from agi_ai.benchmark import TaskExample, build_symbol_copy_suite

try:
    from scripts.compile_architecture_candidates import compile_portfolio
    from scripts.generate_architecture_candidates import generate_candidates
    from scripts.generate_architecture_candidates_v2 import generate_candidates_v2
except ModuleNotFoundError:  # Direct script execution places scripts/ on sys.path.
    from compile_architecture_candidates import compile_portfolio
    from generate_architecture_candidates import generate_candidates
    from generate_architecture_candidates_v2 import generate_candidates_v2


def encode(text: str, device: torch.device) -> Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long, device=device)


def select_examples(seed: int, train_limit: int, ood_limit: int) -> tuple[list[TaskExample], list[TaskExample]]:
    train, ood = build_symbol_copy_suite(seed=seed, ood_examples=max(ood_limit, 1))
    if not 1 <= train_limit <= len(train) or not 1 <= ood_limit <= len(ood):
        raise ValueError("train_limit and ood_limit exceed the generated symbol-copy suite")
    return train[:train_limit], ood[:ood_limit]


def batch_loss(model: nn.Module, examples: list[TaskExample], device: torch.device) -> tuple[Tensor, int]:
    sequences: list[Tensor] = []
    targets: list[Tensor] = []
    starts: list[int] = []
    context_length = int(getattr(model, "context_length", 1_000_000))
    for example in examples:
        prompt = encode(example.prompt, device)
        target = encode(example.target + "\n", device)
        sequence = torch.cat((prompt, target[:-1]))
        window_start = max(0, sequence.numel() - context_length)
        target_drop = max(0, window_start - (prompt.numel() - 1))
        sequences.append(sequence[window_start:])
        targets.append(target[target_drop:])
        starts.append(max(0, prompt.numel() - 1 - window_start))
    max_length = max(sequence.numel() for sequence in sequences)
    input_ids = torch.zeros((len(examples), max_length), dtype=torch.long, device=device)
    for index, sequence in enumerate(sequences):
        input_ids[index, : sequence.numel()] = sequence
    logits = model(input_ids)
    total_loss = logits.sum() * 0.0
    total_target_tokens = 0
    for index, target in enumerate(targets):
        start = starts[index]
        selected = logits[index, start : start + target.numel()]
        total_loss = total_loss + F.cross_entropy(selected, target, reduction="sum")
        total_target_tokens += target.numel()
    total_loss = total_loss / total_target_tokens
    auxiliary_loss = getattr(model, "auxiliary_loss", None)
    if callable(auxiliary_loss):
        total_loss = total_loss + 0.01 * auxiliary_loss()
    return total_loss, int(input_ids.numel())


@torch.no_grad()
def _observed_depths(model: nn.Module) -> list[int]:
    token_depths = getattr(model, "last_token_depths", ())
    if token_depths:
        return [int(value) for row in token_depths for value in row]
    return [int(value) for value in getattr(model, "last_sample_depths", ())]


def generate(model: nn.Module, prompt: str, device: torch.device, max_new_bytes: int) -> tuple[str, list[int]]:
    input_ids = encode(prompt, device).unsqueeze(0)
    generated: list[int] = []
    depths: list[int] = []
    for _ in range(max_new_bytes):
        logits = model(input_ids)[0, -1]
        depths.extend(_observed_depths(model))
        token = int(logits.argmax(dim=-1).item())
        if token == 10:
            break
        generated.append(token)
        next_token = torch.tensor([[token]], dtype=torch.long, device=device)
        input_ids = torch.cat((input_ids, next_token), dim=1)
    return bytes(generated).decode("utf-8", errors="replace"), depths


@torch.no_grad()
def evaluate(model: nn.Module, examples: list[TaskExample], device: torch.device, max_new_bytes: int) -> tuple[dict[str, object], list[int], float]:
    model.eval()
    correct = 0
    teacher_correct = 0
    teacher_total = 0
    teacher_exact = 0
    losses: list[float] = []
    per_task: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    depths: list[int] = []
    started = time.perf_counter()
    for example in examples:
        prediction, observed = generate(model, example.prompt, device, max_new_bytes)
        depths.extend(observed)
        match = prediction == example.target
        correct += int(match)
        per_task[example.task][0] += int(match)
        per_task[example.task][1] += 1
        prompt = encode(example.prompt, device)
        target = encode(example.target + "\n", device)
        sequence = torch.cat((prompt, target[:-1]))
        window_start = max(0, sequence.numel() - int(getattr(model, "context_length", 1_000_000)))
        target_drop = max(0, window_start - (prompt.numel() - 1))
        target_slice = target[target_drop:]
        target_start = max(0, prompt.numel() - 1 - window_start)
        logits = model(sequence[window_start:].unsqueeze(0))[0]
        selected = logits[target_start : target_start + target_slice.numel()]
        losses.append(float(F.cross_entropy(selected, target_slice).cpu()))
        text_target = target_slice[:-1]
        text_predictions = selected[: text_target.numel()].argmax(dim=-1)
        matches = text_predictions.eq(text_target)
        teacher_correct += int(matches.sum().item())
        teacher_total += int(text_target.numel())
        teacher_exact += int(bool(matches.all()))
    elapsed = time.perf_counter() - started
    total = len(examples)
    return ({
        "exact_match": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "mean_target_loss_nats": fmean(losses) if losses else 0.0,
        "per_task": {
            task: {"correct": values[0], "total": values[1], "accuracy": values[0] / values[1]}
            for task, values in sorted(per_task.items())
        },
        "teacher_forced": {
            "exact_match": teacher_exact / total if total else 0.0,
            "byte_accuracy": teacher_correct / teacher_total if teacher_total else 0.0,
            "correct_bytes": teacher_correct,
            "total_bytes": teacher_total,
        },
    }, depths, elapsed)


def _set_training_retrieval_index(model: nn.Module, item: dict[str, object], examples: list[TaskExample], device: torch.device) -> None:
    family = item["family"]
    factors = item["factors"]
    uses_retrieval = family == "retrieval_augmented" or (
        family == "hybrid" and factors.get("combination") == "ssm_plus_retrieval"
    )
    if not uses_retrieval:
        return
    with torch.no_grad():
        vectors = [model.embedding(encode(example.prompt, device)).mean(dim=0) for example in examples]
        token_documents = [example.prompt.encode("utf-8") for example in examples]
        model.set_retrieval_index(torch.stack(vectors), token_documents=token_documents)


def _active_parameters_per_token(
    model: nn.Module,
    item: dict[str, object],
    depths: list[int],
    expert_counts: list[int],
) -> tuple[float, str]:
    family = item["family"]
    total = model.trainable_parameter_count()
    if family == "mixture_of_experts":
        blocks = model.core.blocks
        expert_parameters = sum(
            parameter.numel() for parameter in blocks[0].experts[0].parameters()
        )
        all_expert_parameters = sum(
            parameter.numel()
            for block in blocks
            for expert in block.experts
            for parameter in expert.parameters()
        )
        mean_experts = fmean(expert_counts) if expert_counts else float(
            len(blocks) * model.core.top_k
        )
        return (
            float(total - all_expert_parameters + mean_experts * expert_parameters),
            "measured_mean_expert_dispatch_per_token",
        )
    if family == "dynamic_compute":
        blocks = model.core["blocks"]
        block_parameters = sum(parameter.numel() for parameter in blocks[0].parameters())
        base_parameters = total - sum(parameter.numel() for block in blocks for parameter in block.parameters())
        average_depth = fmean(depths) if depths else float(len(blocks))
        return float(base_parameters + average_depth * block_parameters), "measured_mean_token_depth_times_block_parameters"
    return float(total), "all_trainable_parameters_active_per_token_estimate"


def _profile_forward_flops(model: nn.Module, prompt: str, device: torch.device) -> int | None:
    try:
        from torch.profiler import ProfilerActivity, profile

        ids = encode(prompt, device).unsqueeze(0)
        model.eval()
        with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], with_flops=True) as profiler:
            model(ids)
        return sum(int(event.flops or 0) for event in profiler.key_averages())
    except (RuntimeError, NotImplementedError, ImportError, AttributeError):
        return None


def _peak_memory_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if __import__("sys").platform == "darwin" else value * 1024)


def run_candidate(candidate_id: str, seed: int = 17, steps: int = 50, batch_size: int = 8, train_limit: int = 72, ood_limit: int = 24, learning_rate: float = 1e-3, max_new_bytes: int = 6, device_name: str = "cpu", profile_flops: bool = True, catalog: str = "v1") -> dict[str, object]:
    if min(steps, batch_size, train_limit, ood_limit, max_new_bytes) < 1:
        raise ValueError("steps, batch size, data limits, and generation limit must be positive")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device(device_name)
    if catalog not in {"v1", "v2"}:
        raise ValueError(f"unsupported catalog: {catalog}")
    candidates = generate_candidates_v2() if catalog == "v2" else generate_candidates()
    compiled = compile_portfolio(candidates)
    item = next((row for row in compiled if row["candidate_id"] == candidate_id), None)
    if item is None:
        raise ValueError(f"unknown candidate id: {candidate_id}")
    train_examples, ood_examples = select_examples(seed, train_limit, ood_limit)
    dataset_payload = "\n".join(
        f"{row.split}|{row.task}|{row.prompt}|{row.target}"
        for row in (*train_examples, *ood_examples)
    )
    dataset_sha256 = hashlib.sha256(dataset_payload.encode("utf-8")).hexdigest()
    model = instantiate_candidate(item).to(device)
    _set_training_retrieval_index(model, item, train_examples, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    started = time.perf_counter()
    processed_tokens = 0
    losses: list[float] = []
    depth_observations: list[int] = []
    expert_observations: list[int] = []
    model.train()
    for _ in range(steps):
        batch = random.choices(train_examples, k=batch_size)
        loss, token_count = batch_loss(model, batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        processed_tokens += token_count
        losses.append(float(loss.detach().cpu()))
        depth_observations.extend(_observed_depths(model))
        if item["family"] == "mixture_of_experts":
            expert_observations.extend(model.core.last_token_expert_counts)
    train_seconds = time.perf_counter() - started
    _set_training_retrieval_index(model, item, train_examples, device)
    train_metrics, train_depths, train_eval_seconds = evaluate(model, train_examples, device, max_new_bytes)
    ood_metrics, ood_depths, ood_eval_seconds = evaluate(model, ood_examples, device, max_new_bytes)
    depth_observations.extend(train_depths)
    depth_observations.extend(ood_depths)
    active_parameters, active_method = _active_parameters_per_token(
        model, item, depth_observations, expert_observations
    )
    profiled_flops = _profile_forward_flops(model, train_examples[0].prompt, device) if profile_flops else None
    probe_tokens = len(train_examples[0].prompt.encode("utf-8"))
    total_parameters = model.trainable_parameter_count()
    return {
        "schema_version": "g1-screen-v1",
        "catalog": catalog,
        "candidate_id": candidate_id,
        "family": item["family"],
        "factors": item["factors"],
        "seed": seed,
        "protocol": {
            "task": "symbol_copy_composition",
            "steps": steps,
            "batch_size": batch_size,
            "train_examples": len(train_examples),
            "ood_examples": len(ood_examples),
            "learning_rate": learning_rate,
            "max_new_bytes": max_new_bytes,
            "dataset_sha256": dataset_sha256,
            "optimizer": "AdamW",
            "gradient_clip_norm": 1.0,
            "context_length": int(model.context_length),
            "moe_aux_loss_weight": 0.01,
        },
        "parameters": {
            "total_trainable": total_parameters,
            "estimated_active_per_token": active_parameters,
            "active_parameter_method": active_method,
            "compiler_formula": int(item["compiled_graph"]["parameter_count"]),
        },
        "train": train_metrics,
        "ood": ood_metrics,
        "optimization": {
            "final_train_loss_nats_per_target_byte": losses[-1],
            "mean_train_loss_last_10_steps": fmean(losses[-10:]),
            "processed_input_tokens": processed_tokens,
            "train_seconds": train_seconds,
            "input_tokens_per_second": processed_tokens / train_seconds if train_seconds else 0.0,
            "train_eval_seconds": train_eval_seconds,
            "ood_eval_seconds": ood_eval_seconds,
            "ood_latency_ms_per_example": 1000.0 * ood_eval_seconds / len(ood_examples),
            "peak_process_memory_bytes": _peak_memory_bytes(),
        },
        "compute": {
            "profiled_forward_operator_flops": profiled_flops,
            "profiled_forward_operator_flops_per_probe_input_token": (profiled_flops / probe_tokens) if profiled_flops is not None and probe_tokens else None,
            "coverage_note": "PyTorch profiler reports FLOPs for supported operators only; this is not a complete model FLOPs count.",
        },
        "runtime": {
            "mean_observed_dynamic_depth": fmean(depth_observations) if depth_observations else None,
            "mean_observed_active_experts_per_token": (
                fmean(expert_observations) if expert_observations else None
            ),
        },
        "warning": "Low-budget single-seed synthetic screen; use Pareto filtering and multi-seed confirmation before promotion.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--catalog", choices=("v1", "v2"), default="v1")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-limit", type=int, default=72)
    parser.add_argument("--ood-limit", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-new-bytes", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--skip-flops-profile", action="store_true")
    args = parser.parse_args()
    report = run_candidate(
        args.candidate_id, args.seed, args.steps, args.batch_size, args.train_limit,
        args.ood_limit, args.learning_rate, args.max_new_bytes, args.device,
        not args.skip_flops_profile, args.catalog,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate_id": args.candidate_id, "report": str(args.report), "ood_exact_match": report["ood"]["exact_match"]}), flush=True)


if __name__ == "__main__":
    main()
