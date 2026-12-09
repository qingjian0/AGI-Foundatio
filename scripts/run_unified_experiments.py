"""Run paired UAGI-025 model/objective/seed experiments end to end."""
from __future__ import annotations

import argparse
import json
import tempfile
from argparse import Namespace
from pathlib import Path
from typing import Any

import torch

from agi_ai.benchmark import build_partitioned_suite

try:
    from scripts.materialize_cognitive_dataset import materialize_dataset
    from scripts.aggregate_paired_experiments import aggregate_reports
    from scripts.evaluate_unified_cognitive import (
        baseline_predictions,
        evaluate_model,
        summarize_predictions,
    )
    from scripts.train_unified_cognitive import make_adapter, train
except ModuleNotFoundError:
    from materialize_cognitive_dataset import materialize_dataset
    from aggregate_paired_experiments import aggregate_reports
    from evaluate_unified_cognitive import (
        baseline_predictions,
        evaluate_model,
        summarize_predictions,
    )
    from train_unified_cognitive import make_adapter, train


def run_matrix(args: Namespace) -> dict[str, Any]:
    if args.reference_model not in args.models:
        raise ValueError("reference_model must be included in models")
    if not args.seeds or not args.models or not args.objectives:
        raise ValueError("models, objectives, and seeds must be non-empty")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    evaluation_report_paths: list[Path] = []
    run_count = 0

    with tempfile.TemporaryDirectory(prefix="uagi025-") as temporary:
        root = Path(temporary)
        for seed in args.seeds:
            data_dir = root / f"data-{seed}"
            partitions = build_partitioned_suite(seed, args.examples_per_task)
            examples = [
                item for split_items in partitions.values() for item in split_items
            ]
            train_examples = partitions["train"]
            materialize_dataset(examples, data_dir, seed=seed)

            for objective in args.objectives:
                for model_name in args.models:
                    run_name = f"{model_name}-{objective}-seed{seed}"
                    checkpoint = output_dir / f"{run_name}.pt"
                    training_report = output_dir / f"{run_name}-train.json"
                    evaluation_report = output_dir / f"{run_name}-eval.json"
                    train_args = Namespace(
                        model=model_name,
                        objective=objective,
                        data_dir=data_dir,
                        steps=args.steps,
                        batch_size=args.batch_size,
                        seed=seed,
                        learning_rate=args.learning_rate,
                        device=args.device,
                        checkpoint=checkpoint,
                        report=training_report,
                    )
                    train_metrics = train(train_args)
                    adapter = make_adapter(model_name).to(torch.device(args.device))
                    saved = torch.load(
                        checkpoint,
                        map_location=torch.device(args.device),
                        weights_only=False,
                    )
                    adapter.load_state_dict(saved["model"])

                    split_results: dict[str, Any] = {}
                    baseline_results: dict[str, Any] = {}
                    for split in ("dev", "test", "ood"):
                        split_examples = partitions[split]
                        split_results[split] = evaluate_model(
                            adapter,
                            split_examples,
                            torch.device(args.device),
                            args.max_new_bytes,
                        )
                        baseline_results[split] = {}
                        for baseline in (
                            "always_abstain",
                            "majority",
                            "random_legal",
                            "symbolic_oracle",
                        ):
                            predictions, confidences = baseline_predictions(
                                split_examples,
                                train_examples,
                                baseline,
                                seed,
                            )
                            baseline_results[split][baseline] = summarize_predictions(
                                split_examples, predictions, confidences
                            )

                    result = {
                        "model": model_name,
                        "objective": objective,
                        "seed": seed,
                        "training": train_metrics,
                        "splits": split_results,
                        "baselines": baseline_results,
                    }
                    evaluation_report.write_text(
                        json.dumps(result, indent=2), encoding="utf-8"
                    )
                    reports.append(result)
                    evaluation_report_paths.append(evaluation_report)
                    run_count += 1

    paired = aggregate_reports(
        reports,
        reference_model=args.reference_model,
        metric=args.metric,
        seed=args.bootstrap_seed,
        resamples=args.bootstrap_resamples,
    )
    result = {
        "runs": run_count,
        "models": args.models,
        "objectives": args.objectives,
        "seeds": args.seeds,
        "reference_model": args.reference_model,
        "per_run_reports": [str(path.name) for path in evaluation_report_paths],
        "paired_comparisons": paired,
        "scientific_status": (
            "experiment outputs only; interpret after checking seed count, "
            "paired intervals, benchmark validity, and compute budgets"
        ),
    }
    (output_dir / "experiment-matrix.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def parse_args() -> Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("candidate_a", "candidate_b", "dense_m", "sparse_m"), default=("candidate_a", "dense_m", "sparse_m"))
    parser.add_argument("--objectives", nargs="+", choices=("B0", "B1", "B2", "B3", "B4"), default=("B0", "B2"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 23, 31, 47, 59, 61, 73, 83, 97, 101))
    parser.add_argument("--reference-model", default="candidate_a")
    parser.add_argument("--examples-per-task", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-new-bytes", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--metric", default="splits.ood.constrained_ranking.exact_match")
    parser.add_argument("--bootstrap-seed", type=int, default=17)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path, default=Path("uagi-025-experiments"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(args.examples_per_task, args.steps, args.batch_size, args.max_new_bytes) < 1:
        raise SystemExit("examples-per-task, steps, batch-size, and max-new-bytes must be positive")
    result = run_matrix(args)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
