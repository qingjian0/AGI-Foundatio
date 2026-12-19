"""Run a sequential matched-token-budget matrix for AGI-10M candidates."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from train_agi_10m_candidate import SUPPORTED_CANDIDATES, corpus_sha256, training_steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--candidates", nargs="+", choices=SUPPORTED_CANDIDATES,
                        default=list(SUPPORTED_CANDIDATES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--token-budget", type=int, default=262_144)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/agi-10m-matched-v1"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty metric set")
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    if not args.corpus.is_file():
        raise SystemExit(f"corpus not found: {args.corpus}")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("seeds must be non-empty and unique")
    steps = training_steps(args.token_budget, args.batch_size, args.sequence_length)
    trainer = Path(__file__).with_name("train_agi_10m_candidate.py")
    commands: list[list[str]] = []

    for candidate in args.candidates:
        for seed in args.seeds:
            run_dir = args.output_dir / candidate / f"seed-{seed}"
            commands.append([
                sys.executable, str(trainer),
                "--candidate", candidate,
                "--corpus", str(args.corpus),
                "--token-budget", str(args.token_budget),
                "--batch-size", str(args.batch_size),
                "--sequence-length", str(args.sequence_length),
                "--learning-rate", str(args.learning_rate),
                "--weight-decay", str(args.weight_decay),
                "--warmup-ratio", str(args.warmup_ratio),
                "--eval-batches", str(args.eval_batches),
                "--seed", str(seed),
                "--device", args.device,
                "--threads", str(args.threads),
                "--checkpoint", str(run_dir / "model.pt"),
                "--report", str(run_dir / "report.json"),
            ])

    if args.dry_run:
        print(json.dumps({
            "protocol": "agi-10m-matched-byte-lm-v1",
            "candidate_count": len(args.candidates),
            "seed_count": len(args.seeds),
            "run_count": len(commands),
            "steps_per_run": steps,
            "tokens_per_run": args.token_budget,
            "total_matrix_training_tokens": args.token_budget * len(commands),
            "execution_policy": "sequential_to_bound_memory_and_cpu_contention",
            "commands": commands,
            "status": "dry_run",
        }, ensure_ascii=False, indent=2))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    expected_corpus_hash = corpus_sha256(args.corpus)
    for command in commands:
        corpus_index = command.index("--corpus") + 2
        command[corpus_index:corpus_index] = ["--corpus-sha256", expected_corpus_hash]
    output_rows: list[dict[str, Any]] = []
    for command in commands:
        subprocess.run(command, check=True)
        report_path = Path(command[command.index("--report") + 1])
        output_rows.append(json.loads(report_path.read_text(encoding="utf-8")))

    corpus_hashes = {row["corpus"]["sha256"] for row in output_rows}
    token_budgets = {row["training"]["tokens_processed"] for row in output_rows}
    if corpus_hashes != {expected_corpus_hash}:
        raise RuntimeError("matrix runs did not use the expected identical corpus bytes")
    if token_budgets != {args.token_budget}:
        raise RuntimeError(f"matrix token budgets differ: {sorted(token_budgets)}")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in output_rows:
        grouped.setdefault(row["candidate"], []).append(row)
    candidate_summary = {}
    for candidate, reports in sorted(grouped.items()):
        candidate_summary[candidate] = {
            "trainable_parameters": reports[0]["model_parameters"],
            "validation_bits_per_byte": summarize(
                [float(row["validation"]["bits_per_byte"]) for row in reports]
            ),
            "test_bits_per_byte": summarize(
                [float(row["test"]["bits_per_byte"]) for row in reports]
            ),
            "training_tokens_per_second": summarize(
                [float(row["training"]["mean_training_tokens_per_second"]) for row in reports]
            ),
            "per_seed_reports": [
                str(args.output_dir / candidate / f"seed-{row['seed']}" / "report.json")
                for row in reports
            ],
        }
    summary = {
        "protocol": "agi-10m-matched-byte-lm-v1",
        "corpus_sha256": next(iter(corpus_hashes)),
        "token_budget_per_candidate_seed": args.token_budget,
        "batch_size": args.batch_size,
        "sequence_length": args.sequence_length,
        "seeds": args.seeds,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay_matrix_tensors": args.weight_decay,
            "weight_decay_vectors": 0.0,
            "warmup_ratio": args.warmup_ratio,
            "schedule": "linear_warmup_then_cosine_to_10_percent",
            "gradient_clip_norm": 1.0,
        },
        "candidates": candidate_summary,
        "evidence_boundary": "byte-LM loss and throughput only; no AGI or capability ranking",
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"summary": str(summary_path), "runs": len(output_rows), "status": "completed"}))


if __name__ == "__main__":
    main()
