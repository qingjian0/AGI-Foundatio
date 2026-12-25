"""Paired hierarchical bootstrap aggregation for retrieval benchmark v2."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

SEEDS = (17, 29, 43)
SPLITS = ("assignment_ood", "key_id_ood", "key_prefix_ood", "unseen_value_ood", "format_ood")
METRICS = (
    "raw_exact_match", "threshold_gated_exact_match", "answerable_exact_match",
    "unknown_exact_match", "balanced_accuracy", "false_accept_rate",
    "false_unknown_rate", "byte_accuracy", "auroc", "auprc",
)
PAIRED_METRICS = (
    "raw_exact_match", "threshold_gated_exact_match", "answerable_exact_match",
    "unknown_exact_match", "balanced_accuracy",
)


def _auc(labels: list[int], scores: list[float]) -> float:
    positives, negatives = sum(labels), len(labels) - sum(labels)
    if not positives or not negatives:
        raise ValueError("AUROC requires both labels")
    ordered = sorted(zip(scores, labels, strict=True), key=lambda x: x[0])
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        rank = ((index + 1) + end) / 2.0
        rank_sum += rank * sum(label for _, label in ordered[index:end])
        index = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _ap(labels: list[int], scores: list[float]) -> float:
    positives = sum(labels)
    if not positives or positives == len(labels):
        raise ValueError("AUPRC requires both labels")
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
        recall = tp / positives
        area += (recall - previous_recall) * (tp / seen)
        previous_recall = recall
        index = end
    return area


def _score(rows: list[dict[str, Any]], threshold: float) -> dict[str, float]:
    if not rows:
        raise ValueError("empty prediction group")
    labels = [int(row["answerable"]) for row in rows]
    scores = [float(row["answerability_margin"]) for row in rows]
    predicted = [int(score >= threshold) for score in scores]
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predicted, strict=True))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predicted, strict=True))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predicted, strict=True))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predicted, strict=True))
    answered = [row for row in rows if int(row["answerable"]) == 1]
    unknown = [row for row in rows if int(row["answerable"]) == 0]
    raw_correct = sum(row["raw_prediction"] == row["target"] for row in rows)
    gated_correct = sum(row["gated_prediction"] == row["target"] for row in rows)
    answerable_correct = sum(row["raw_prediction"] == row["target"] for row in answered)
    unknown_correct = sum(row["raw_prediction"] == "UNKNOWN" for row in unknown)
    byte_correct = byte_total = 0
    for row in rows:
        expected = str(row["target"]).encode("utf-8")
        actual = bytes(row["raw_prediction_bytes"])
        byte_correct += sum(a == b for a, b in zip(expected, actual))
        byte_total += max(len(expected), len(actual))
    answerable_recall = tp / (tp + fn) if tp + fn else 0.0
    unknown_recall = tn / (tn + fp) if tn + fp else 0.0
    return {
        "raw_exact_match": raw_correct / len(rows),
        "threshold_gated_exact_match": gated_correct / len(rows),
        "answerable_exact_match": answerable_correct / len(answered) if answered else 0.0,
        "unknown_exact_match": unknown_correct / len(unknown) if unknown else 0.0,
        "balanced_accuracy": (answerable_recall + unknown_recall) / 2,
        "false_accept_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_unknown_rate": fn / (fn + tp) if fn + tp else 0.0,
        "byte_accuracy": byte_correct / byte_total if byte_total else 0.0,
        "auroc": _auc(labels, scores),
        "auprc": _ap(labels, scores),
    }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute percentile of empty list")
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _strata(rows: list[dict[str, Any]]) -> dict[tuple[int, int], list[str]]:
    groups: dict[tuple[int, int], list[str]] = defaultdict(list)
    for row in rows:
        groups[(int(row["fact_count"]), int(row["answerable"]))].append(row["sample_id"])
    return dict(groups)


def _draw_ids(groups: dict[tuple[int, int], list[str]], rng: random.Random) -> list[str]:
    result = []
    for key in sorted(groups):
        members = groups[key]
        result.extend(rng.choice(members) for _ in members)
    return result


def _validate_report(report: dict[str, Any], seeds: tuple[int, ...]) -> dict[int, dict[str, Any]]:
    if report.get("schema_version") != "top30-retrieval-matrix-v2" or report.get("status") != "COMPLETED":
        raise ValueError("invalid retrieval-v2 report schema or status")
    candidate = report.get("candidate_id")
    if not isinstance(candidate, str) or not candidate:
        raise ValueError("candidate_id must be non-empty")
    runs = report.get("runs")
    if not isinstance(runs, list) or tuple(sorted(int(x["seed"]) for x in runs)) != tuple(sorted(seeds)):
        raise ValueError(f"{candidate}: seed set mismatch")
    result = {}
    for run in runs:
        seed = int(run["seed"])
        if seed in result:
            raise ValueError(f"{candidate}: duplicate seed {seed}")
        digest = run.get("manifest_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"{candidate}/{seed}: invalid manifest hash")
        protocol = run.get("protocol", {})
        if int(protocol.get("context_length_common", -1)) != 512:
            raise ValueError(f"{candidate}/{seed}: common context must be 512")
        if int(protocol.get("steps", -1)) != int(report.get("steps_per_seed", -2)):
            raise ValueError(f"{candidate}/{seed}: training step mismatch")
        threshold_block = run.get("threshold_selection", {})
        if threshold_block.get("threshold_source") != "mixed_validation_only":
            raise ValueError(f"{candidate}/{seed}: threshold must use mixed validation only")
        threshold = float(threshold_block["threshold"])
        if not math.isfinite(threshold):
            raise ValueError(f"{candidate}/{seed}: non-finite threshold")
        evaluation = run.get("evaluation", {})
        if set(evaluation) != set(SPLITS):
            raise ValueError(f"{candidate}/{seed}: split set mismatch")
        clean = {}
        for split in SPLITS:
            rows = evaluation[split].get("predictions")
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"{candidate}/{seed}/{split}: predictions missing")
            seen, normalized = set(), []
            for row in rows:
                sample_id = row.get("sample_id")
                if not isinstance(sample_id, str) or sample_id in seen:
                    raise ValueError(f"{candidate}/{seed}/{split}: duplicate sample ID")
                seen.add(sample_id)
                if int(row.get("answerable", -1)) not in (0, 1):
                    raise ValueError(f"{candidate}/{seed}/{split}/{sample_id}: invalid label")
                raw_bytes = row.get("raw_prediction_bytes")
                if not isinstance(raw_bytes, list) or any(
                    isinstance(x, bool) or not isinstance(x, int) or not 0 <= x <= 255
                    for x in raw_bytes
                ):
                    raise ValueError(f"{candidate}/{seed}/{split}/{sample_id}: invalid raw byte IDs")
                if not math.isfinite(float(row["answerability_margin"])):
                    raise ValueError(f"{candidate}/{seed}/{split}/{sample_id}: non-finite score")
                normalized.append(row)
            if {int(row["answerable"]) for row in normalized} != {0, 1}:
                raise ValueError(f"{candidate}/{seed}/{split}: both classes are required")
            clean[split] = {"rows": normalized, "by_id": {row["sample_id"]: row for row in normalized}}
        result[seed] = {
            "manifest": digest, "protocol": protocol, "threshold": threshold, "evaluation": clean
        }
    return result


def _seed_score(run: dict[str, Any], split: str) -> dict[str, float]:
    return _score(run["evaluation"][split]["rows"], run["threshold"])


def _bootstrap_absolute(
    runs: dict[int, dict[str, Any]], split: str, metric: str, seeds: tuple[int, ...],
    replicates: int, rng: random.Random,
) -> list[float]:
    outputs = []
    for _ in range(replicates):
        chosen = [rng.choice(seeds) for _ in seeds]
        seed_scores = []
        for seed in chosen:
            block = runs[seed]["evaluation"][split]
            sampled_ids = _draw_ids(_strata(block["rows"]), rng)
            sampled = [block["by_id"][sample_id] for sample_id in sampled_ids]
            seed_scores.append(_score(sampled, runs[seed]["threshold"])[metric])
        outputs.append(statistics.fmean(seed_scores))
    return outputs


def _bootstrap_delta(
    candidate: dict[int, dict[str, Any]], reference: dict[int, dict[str, Any]],
    split: str, metric: str, seeds: tuple[int, ...], replicates: int, rng: random.Random,
) -> list[float]:
    outputs = []
    for _ in range(replicates):
        chosen = [rng.choice(seeds) for _ in seeds]
        deltas = []
        for seed in chosen:
            left, right = candidate[seed]["evaluation"][split], reference[seed]["evaluation"][split]
            sampled_ids = _draw_ids(_strata(left["rows"]), rng)
            left_rows = [left["by_id"][sample_id] for sample_id in sampled_ids]
            right_rows = [right["by_id"][sample_id] for sample_id in sampled_ids]
            deltas.append(
                _score(left_rows, candidate[seed]["threshold"])[metric]
                - _score(right_rows, reference[seed]["threshold"])[metric]
            )
        outputs.append(statistics.fmean(deltas))
    return outputs


def aggregate_reports(
    reports: list[dict[str, Any]], seeds: tuple[int, ...] = SEEDS,
    replicates: int = 2000, bootstrap_seed: int = 20261214,
    reference_candidate: str = "HIE-005",
) -> dict[str, Any]:
    if replicates < 100:
        raise ValueError("bootstrap replicates must be >= 100")
    loaded, metadata = {}, {}
    for report in reports:
        candidate = str(report.get("candidate_id", ""))
        if candidate in loaded:
            raise ValueError(f"duplicate candidate report: {candidate}")
        loaded[candidate] = _validate_report(report, seeds)
        actual = int(report.get("actual_parameter_count", 0))
        compiled = int(report.get("compiled_parameter_count", 0))
        if actual != compiled:
            raise ValueError(f"{candidate}: actual and compiled parameter counts differ")
        metadata[candidate] = {
            "family": report.get("family", "unknown"),
            "actual_parameter_count": actual,
            "compiled_parameter_count": compiled,
            "steps_per_seed": int(report.get("steps_per_seed", 0)),
        }
    if not loaded:
        raise ValueError("no reports supplied")
    if reference_candidate not in loaded:
        raise ValueError(f"reference candidate {reference_candidate} is missing")
    reference = loaded[reference_candidate]
    protocol_fields = (
        "steps", "batch_size", "learning_rate", "optimizer", "gradient_clip_norm",
        "context_length_common", "examples_per_fact_count", "max_new_bytes",
    )
    manifest = {seed: reference[seed]["manifest"] for seed in seeds}
    for candidate, runs in loaded.items():
        for seed in seeds:
            if runs[seed]["manifest"] != manifest[seed]:
                raise ValueError(f"{candidate}/{seed}: manifest differs from reference")
            for field in protocol_fields:
                if runs[seed]["protocol"].get(field) != reference[seed]["protocol"].get(field):
                    raise ValueError(f"{candidate}/{seed}: protocol mismatch: {field}")
            for split in SPLITS:
                left, right = runs[seed]["evaluation"][split]["by_id"], reference[seed]["evaluation"][split]["by_id"]
                if set(left) != set(right):
                    raise ValueError(f"{candidate}/{seed}/{split}: sample IDs differ")
                for sample_id in left:
                    for field in ("target", "answerable", "fact_count", "target_index"):
                        if left[sample_id].get(field) != right[sample_id].get(field):
                            raise ValueError(f"{candidate}/{seed}/{split}: paired {field} mismatch")

    rng = random.Random(bootstrap_seed)
    candidate_output = {}
    for candidate, runs in sorted(loaded.items()):
        split_output = {}
        for split in SPLITS:
            per_seed = {str(seed): _seed_score(runs[seed], split) for seed in seeds}
            metric_output = {}
            for metric in METRICS:
                observed = [per_seed[str(seed)][metric] for seed in seeds]
                bootstrap = _bootstrap_absolute(runs, split, metric, seeds, replicates, rng)
                metric_output[metric] = {
                    "mean_across_seeds": statistics.fmean(observed),
                    "population_sd_across_seeds": statistics.pstdev(observed),
                    "ci95_percentile": [
                        _percentile(bootstrap, 0.025), _percentile(bootstrap, 0.975)
                    ],
                }
            counts = sorted({
                int(row["fact_count"])
                for seed in seeds for row in runs[seed]["evaluation"][split]["rows"]
            })
            by_fact_count = {}
            for count in counts:
                seed_group_metrics = {}
                for seed in seeds:
                    seed_run = runs[seed]
                    group = [
                        row for row in seed_run["evaluation"][split]["rows"]
                        if int(row["fact_count"]) == count
                    ]
                    seed_group_metrics[str(seed)] = _score(group, seed_run["threshold"])
                by_fact_count[str(count)] = {
                    metric: statistics.fmean(seed_group_metrics[str(seed)][metric] for seed in seeds)
                    for metric in (
                        "raw_exact_match", "threshold_gated_exact_match",
                        "answerable_exact_match", "unknown_exact_match", "balanced_accuracy",
                    )
                }
            split_output[split] = {
                "metrics": metric_output, "per_seed": per_seed, "by_fact_count": by_fact_count
            }
        candidate_output[candidate] = {**metadata[candidate], "splits": split_output}

    paired_output = {}
    for candidate, runs in sorted(loaded.items()):
        if candidate == reference_candidate:
            continue
        split_output = {}
        for split in SPLITS:
            metrics = {}
            for metric in PAIRED_METRICS:
                per_seed = [
                    _seed_score(runs[seed], split)[metric]
                    - _seed_score(reference[seed], split)[metric]
                    for seed in seeds
                ]
                bootstrap = _bootstrap_delta(runs, reference, split, metric, seeds, replicates, rng)
                low, high = _percentile(bootstrap, 0.025), _percentile(bootstrap, 0.975)
                metrics[metric] = {
                    "mean_paired_delta": statistics.fmean(per_seed),
                    "ci95_percentile": [low, high],
                    "confidence_excludes_zero": low > 0 or high < 0,
                }
            split_output[split] = metrics
        paired_output[candidate] = {
            "reference_candidate": reference_candidate, "splits": split_output
        }

    return {
        "schema_version": "top30-retrieval-matrix-aggregate-v2",
        "status": "PASS",
        "candidate_count": len(candidate_output),
        "seed_count": len(seeds),
        "seeds": list(seeds),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": bootstrap_seed,
        "reference_candidate": reference_candidate,
        "manifest_sha256_by_seed": {str(seed): manifest[seed] for seed in seeds},
        "resampling": (
            "Hierarchical paired bootstrap: resample seed blocks, then examples within "
            "fact-count x answerability strata. Candidate/reference share identical draws."
        ),
        "candidates": candidate_output,
        "paired_deltas_vs_reference": paired_output,
        "interpretation": (
            "Intervals apply to this synthetic retrieval protocol; they do not establish "
            "natural-language ability or general AGI capability."
        ),
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Retrieval Benchmark V2 Aggregate", "",
        (f"Status: **{result['status']}** | Candidates: {result['candidate_count']} | "
        f"Seeds: {result['seeds']} | Bootstrap replicates: {result['bootstrap_replicates']}"), "",
        f"Reference candidate: {result['reference_candidate']}", "",
        ("95% intervals use hierarchical paired resampling over seed and "
        "fact-count × answerability strata."), "",
    ]
    for candidate, block in sorted(result["candidates"].items()):
        lines.extend([
            f"## {candidate}", "",
            f"Family: {block['family']} | Parameters: {block['actual_parameter_count']:,}", "",
            "| Split | Raw EM | Gated EM | Answerable EM | Unknown EM | Balanced Acc. | False Accept | False Unknown | Byte Accuracy | AUROC | AUPRC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for split, split_block in block["splits"].items():
            cells = []
            for metric in METRICS:
                item = split_block["metrics"][metric]
                mean = item["mean_across_seeds"] * 100
                low, high = (x * 100 for x in item["ci95_percentile"])
                cells.append(f"{mean:.2f}% [{low:.2f}, {high:.2f}]")
            lines.append(f"| {split} | " + " | ".join(cells) + " |")
        lines.append("")
    for candidate, block in sorted(result["paired_deltas_vs_reference"].items()):
        lines.extend([f"## {candidate} vs {block['reference_candidate']}", ""])
        for split, metrics in block["splits"].items():
            lines.extend([f"### {split}", "", "| Metric | Paired delta | 95% CI |", "|---|---:|---:|"])
            for metric, item in metrics.items():
                mean = item["mean_paired_delta"] * 100
                low, high = (x * 100 for x in item["ci95_percentile"])
                lines.append(f"| {metric} | {mean:+.2f} pp | [{low:+.2f}, {high:+.2f}] pp |")
            lines.append("")
    lines.extend([result["interpretation"], ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path)
    parser.add_argument("--reference-candidate", default="HIE-005")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261214)
    args = parser.parse_args()
    paths = sorted(args.reports.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no candidate reports in {args.reports}")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    result = aggregate_reports(
        reports, replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed, reference_candidate=args.reference_candidate,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({
        "status": result["status"], "candidate_count": result["candidate_count"],
        "seed_count": result["seed_count"], "output": str(args.output),
    }), flush=True)


if __name__ == "__main__":
    main()
