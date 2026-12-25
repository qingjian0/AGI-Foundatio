"""Validate and aggregate the 30 paired-seed Top-30 retrieval reports."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "experiments/architecture-search/top30-unified-registry-v1.json"
EXPECTED_SEEDS = (17, 29, 43)
EXPECTED_SPLITS = ("assignment_ood", "key_ood", "format_ood", "unknown_ood")
EXPECTED_STEPS = 400


def _finite_score(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")  # noqa: TRY004 - preserve validation API
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"{label} outside [0, 1]: {score}")
    return score


def _pareto_fronts(rows: list[dict[str, Any]]) -> dict[str, int]:
    remaining = {row["candidate_id"]: row for row in rows}
    ranks: dict[str, int] = {}
    front = 1
    while remaining:
        current = []
        for candidate_id, row in remaining.items():
            values = row["metrics"]
            dominated = False
            for other_id, other in remaining.items():
                if candidate_id == other_id:
                    continue
                other_values = other["metrics"]
                if all(other_values[key] >= values[key] for key in EXPECTED_SPLITS) and any(
                    other_values[key] > values[key] for key in EXPECTED_SPLITS
                ):
                    dominated = True
                    break
            if not dominated:
                current.append(candidate_id)
        if not current:
            raise AssertionError("Pareto front computation made no progress")
        for candidate_id in current:
            ranks[candidate_id] = front
            del remaining[candidate_id]
        front += 1
    return ranks


def aggregate_reports(
    registry: dict[str, Any],
    report_dir: Path,
    expected_steps: int = EXPECTED_STEPS,
    expected_seeds: tuple[int, ...] = EXPECTED_SEEDS,
) -> dict[str, Any]:
    candidates = registry.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 30:
        raise ValueError("registry must contain exactly 30 candidates")
    expected = {row["candidate_id"]: row for row in candidates}
    if len(expected) != 30:
        raise ValueError("registry candidate IDs are not unique")

    reports: dict[str, dict[str, Any]] = {}
    seed_hashes: dict[int, set[str]] = {seed: set() for seed in expected_seeds}
    for candidate_id, source in expected.items():
        path = report_dir / f"{candidate_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing candidate report: {path}")
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("schema_version") != "top30-retrieval-matrix-v1":
            raise ValueError(f"{candidate_id}: schema_version mismatch")
        if report.get("status") != "COMPLETED":
            raise ValueError(f"{candidate_id}: report is not COMPLETED")
        if report.get("candidate_id") != candidate_id:
            raise ValueError(f"{candidate_id}: report candidate_id mismatch")
        expected_catalog = "v2" if candidate_id.startswith("V2-") else "v1"
        if report.get("catalog") != expected_catalog:
            raise ValueError(f"{candidate_id}: catalog mismatch")
        if report.get("family") != source["family"]:
            raise ValueError(f"{candidate_id}: family mismatch")
        if int(report.get("steps_per_seed", -1)) != expected_steps:
            raise ValueError(f"{candidate_id}: steps_per_seed mismatch")
        runs = report.get("runs")
        if not isinstance(runs, list):
            raise ValueError(f"{candidate_id}: runs must be a list")  # noqa: TRY004 - preserve validation API
        observed_seeds = tuple(sorted(int(run["seed"]) for run in runs))
        if observed_seeds != tuple(sorted(expected_seeds)):
            raise ValueError(f"{candidate_id}: expected seeds {expected_seeds}, got {observed_seeds}")
        per_seed: dict[int, dict[str, float]] = {}
        params_seen = set()
        for run in runs:
            seed = int(run["seed"])
            if seed in per_seed:
                raise ValueError(f"{candidate_id}: duplicate seed {seed}")
            if run.get("candidate_id") != candidate_id:
                raise ValueError(f"{candidate_id}: nested run ID mismatch")
            protocol = run.get("protocol", {})
            if protocol.get("steps") != expected_steps:
                raise ValueError(f"{candidate_id} seed {seed}: training step mismatch")
            if protocol.get("context_length_common") != 512:
                raise ValueError(f"{candidate_id} seed {seed}: common context mismatch")
            data_hash = run.get("dataset_sha256")
            if not isinstance(data_hash, str) or len(data_hash) != 64:
                raise ValueError(f"{candidate_id} seed {seed}: invalid dataset SHA-256")
            seed_hashes[seed].add(data_hash)
            parameter_block = run.get("parameters", {})
            actual = int(parameter_block["actual_trainable"])
            compiled = int(parameter_block["compiler_formula"])
            if actual != compiled:
                raise ValueError(f"{candidate_id} seed {seed}: compiler/actual parameter mismatch")
            params_seen.add(actual)
            split_metrics = run.get("evaluation", {})
            scores = {}
            for split in EXPECTED_SPLITS:
                if split not in split_metrics:
                    raise ValueError(f"{candidate_id} seed {seed}: missing {split}")
                scores[split] = _finite_score(
                    split_metrics[split].get("exact_match"),
                    f"{candidate_id}/{seed}/{split}/exact_match",
                )
            per_seed[seed] = scores
        if len(params_seen) != 1:
            raise ValueError(f"{candidate_id}: parameter count changed across seeds")
        seed_metric_values = {
            split: [per_seed[seed][split] for seed in expected_seeds]
            for split in EXPECTED_SPLITS
        }
        metric_means = {split: fmean(values) for split, values in seed_metric_values.items()}
        metric_sds = {split: pstdev(values) for split, values in seed_metric_values.items()}
        reports[candidate_id] = {
            "candidate_id": candidate_id,
            "family": source["family"],
            "g3_rank": int(source["rank"]),
            "actual_parameters": next(iter(params_seen)),
            "metrics": metric_means,
            "metric_sd": metric_sds,
            "per_seed": {
                str(seed): per_seed[seed] for seed in expected_seeds
            },
        }

    bad_hashes = {seed: len(values) for seed, values in seed_hashes.items() if len(values) != 1}
    if bad_hashes:
        raise ValueError(f"dataset manifest mismatch across candidates by seed: {bad_hashes}")

    rows = list(reports.values())
    pareto = _pareto_fronts(rows)
    for row in rows:
        row["pareto_front"] = pareto[row["candidate_id"]]
    for split in EXPECTED_SPLITS:
        ordered = sorted(rows, key=lambda row: (-row["metrics"][split], row["g3_rank"], row["candidate_id"]))
        for rank, row in enumerate(ordered, start=1):
            row.setdefault("task_ranks", {})[split] = rank

    rows.sort(key=lambda row: (row["pareto_front"], -sum(row["metrics"].values()), row["g3_rank"]))
    return {
        "schema_version": "top30-retrieval-matrix-aggregate-v1",
        "status": "PASS",
        "candidate_count": len(rows),
        "seed_count": len(expected_seeds),
        "seeds": list(expected_seeds),
        "steps_per_seed": expected_steps,
        "split_names": list(EXPECTED_SPLITS),
        "dataset_hash_consistency": {
            str(seed): next(iter(seed_hashes[seed])) for seed in expected_seeds
        },
        "pareto_objectives": list(EXPECTED_SPLITS),
        "ranking_warning": (
            "Pareto fronts and per-task ranks describe only this synthetic retrieval protocol. "
            "They are not a general intelligence ranking or architecture promotion."
        ),
        "candidates": rows,
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Top-30 retrieval matrix aggregate",
        "",
        (f"Status: **{result['status']}** — {result['candidate_count']} candidates, "
        f"{result['seed_count']} paired seeds."),
        "",
        "Scores are means across seeds; parentheses contain population standard deviations.",
        "All four OOD score columns are separate objectives. Pareto fronts are descriptive only.",
        "",
        "| Pareto | G3 rank | Candidate | Family | Params | Assignment | Key OOD | Format | Unknown |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["candidates"]:
        values = []
        for split in EXPECTED_SPLITS:
            score = row["metrics"][split] * 100
            sd = row["metric_sd"][split] * 100
            values.append(f"{score:.2f}% ({sd:.2f})")
        lines.append(
            f"| {row['pareto_front']} | {row['g3_rank']} | {row['candidate_id']} | "
            f"{row['family']} | {row['actual_parameters']:,} | " + " | ".join(values) + " |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        result["ranking_warning"],
        "",
        ("This matrix does not test Chinese/English open-domain factual QA, code/math retrieval, "
        "multi-hop reasoning, or planning. Those remain separate validation gates."),
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--reports", type=Path, default=Path("artifacts/top30/retrieval"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/top30/retrieval-aggregate-v1.json"))
    parser.add_argument("--markdown", type=Path, default=Path("artifacts/top30/retrieval-aggregate-v1.md"))
    parser.add_argument("--steps", type=int, default=EXPECTED_STEPS)
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    result = aggregate_reports(registry, args.reports, expected_steps=args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "candidate_count": result["candidate_count"],
        "seeds": result["seeds"],
        "pareto_front_size": sum(row["pareto_front"] == 1 for row in result["candidates"]),
        "output": str(args.output),
        "markdown": str(args.markdown),
    }, indent=2))


if __name__ == "__main__":
    main()
