"""Evaluate paired F1 autoregressive and F2 exact-copy decoding from trained checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from agi_ai.fact_slot_fusion import FactSlotFusionModel, build_fusion_batch
from scripts.generate_architecture_candidates import generate_candidates
from scripts.run_top30_fusion_training import (
    CONTEXT_LENGTH,
    _candidate_model,
    _state_sha256,
)
from scripts.top30_retrieval_dataset_v2 import (
    RetrievalExample,
    build_suite,
    manifest_sha256,
    parse_prompt,
)


def _prompt_batch(examples: list[RetrievalExample], device: torch.device) -> dict[str, Any]:
    metadata = build_fusion_batch([row.prompt for row in examples])
    encoded = [row.prompt.encode("utf-8") for row in examples]
    width = max(len(value) for value in encoded)
    if width > CONTEXT_LENGTH:
        raise ValueError("evaluation prompt exceeds the configured context")
    input_ids = torch.zeros((len(examples), width), dtype=torch.long, device=device)
    for index, value in enumerate(encoded):
        input_ids[index, :len(value)] = torch.tensor(list(value), dtype=torch.long, device=device)
    return {"input_ids": input_ids, **metadata}


def _select_threshold(labels: list[int], scores: list[float]) -> dict[str, float]:
    if not labels or len(labels) != len(scores):
        raise ValueError("validation labels and route scores must be non-empty and aligned")
    values = sorted(set(scores))
    candidates = [0.0]
    candidates.extend((left + right) / 2.0 for left, right in zip(values, values[1:]))
    candidates.append(1.0)
    candidates = sorted(set(max(0.0, min(1.0, value)) for value in candidates))
    scored = []
    for threshold in candidates:
        predicted = [int(value >= threshold) for value in scores]
        tp = sum(y == 1 and p == 1 for y, p in zip(labels, predicted, strict=True))
        tn = sum(y == 0 and p == 0 for y, p in zip(labels, predicted, strict=True))
        positives = sum(labels)
        negatives = len(labels) - positives
        tpr = tp / positives if positives else 0.0
        tnr = tn / negatives if negatives else 0.0
        scored.append(((tpr + tnr) / 2.0, threshold))
    best = max(score for score, _ in scored)
    threshold = max(value for score, value in scored if score == best)
    return {"threshold": threshold, "validation_balanced_accuracy": best}


@torch.no_grad()
def _infer_split(
    model: FactSlotFusionModel,
    examples: list[RetrievalExample],
    device: torch.device,
    threshold: float,
) -> dict[str, Any]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for example in examples:
        batch = _prompt_batch([example], device)
        outputs = model(
            batch["input_ids"],
            query_keys=batch["query_keys"],
            fact_keys=batch["fact_keys"],
            value_token_ids=batch["value_token_ids"],
            answer_positions=batch["answer_positions"],
        )
        route_probability = float(torch.sigmoid(outputs["route_logits"][0]).cpu())
        slot_index = int(outputs["slot_logits"][0].argmax(dim=-1).cpu())
        prediction = model.generate(
            batch["input_ids"],
            query_keys=batch["query_keys"],
            fact_keys=batch["fact_keys"],
            value_token_ids=batch["value_token_ids"],
            answer_positions=batch["answer_positions"],
            max_new_bytes=12,
            answerable_threshold=0.0,
            include_slot_pointer=True,
        )[0].decode("utf-8", errors="replace")
        answerable = example.metadata["answerable"] == "true"
        predicted_answerable = route_probability >= threshold
        gated_prediction = prediction if predicted_answerable else "UNKNOWN"
        target_index = int(example.metadata["target_index"])
        facts, query = parse_prompt(example.prompt)
        rows.append({
            "sample_id": example.sample_id,
            "target": example.target,
            "prediction": prediction,
            "gated_prediction": gated_prediction,
            "answerable": int(answerable),
            "route_probability": route_probability,
            "predicted_answerable": int(predicted_answerable),
            "slot_index": slot_index,
            "target_index": target_index,
            "localization_correct": bool(answerable and slot_index == target_index),
            "query_key": query,
            "fact_count": len(facts),
        })
    answerable_rows = [row for row in rows if row["answerable"]]
    unknown_rows = [row for row in rows if not row["answerable"]]
    tp = sum(row["predicted_answerable"] == 1 for row in answerable_rows)
    tn = sum(row["predicted_answerable"] == 0 for row in unknown_rows)
    fp = sum(row["predicted_answerable"] == 1 for row in unknown_rows)
    fn = sum(row["predicted_answerable"] == 0 for row in answerable_rows)
    answerable_recall = tp / len(answerable_rows) if answerable_rows else 0.0
    unknown_recall = tn / len(unknown_rows) if unknown_rows else 0.0
    return {
        "metrics": {
            "examples": len(rows),
            "answerable_examples": len(answerable_rows),
            "unknown_examples": len(unknown_rows),
            "raw_exact_match": sum(row["prediction"] == row["target"] for row in rows) / len(rows),
            "gated_exact_match": sum(row["gated_prediction"] == row["target"] for row in rows) / len(rows),
            # Legacy fields remain aliases for the raw, ungated output.
            "answerable_exact_match": (
                sum(row["prediction"] == row["target"] for row in answerable_rows) / len(answerable_rows)
                if answerable_rows else 0.0
            ),
            "unknown_exact_match": (
                sum(row["prediction"] == row["target"] for row in unknown_rows) / len(unknown_rows)
                if unknown_rows else 0.0
            ),
            "raw_answerable_exact_match": (
                sum(row["prediction"] == row["target"] for row in answerable_rows) / len(answerable_rows)
                if answerable_rows else 0.0
            ),
            "raw_unknown_exact_match": (
                sum(row["prediction"] == row["target"] for row in unknown_rows) / len(unknown_rows)
                if unknown_rows else 0.0
            ),
            "gated_answerable_exact_match": (
                sum(row["gated_prediction"] == row["target"] for row in answerable_rows)
                / len(answerable_rows)
                if answerable_rows else 0.0
            ),
            "gated_unknown_exact_match": (
                sum(row["gated_prediction"] == row["target"] for row in unknown_rows)
                / len(unknown_rows)
                if unknown_rows else 0.0
            ),
            "localization_accuracy": (
                sum(row["localization_correct"] for row in answerable_rows) / len(answerable_rows)
                if answerable_rows else 0.0
            ),
            "true_answerable": tp,
            "true_unknown": tn,
            "false_accept": fp,
            "false_unknown": fn,
            "false_accept_rate": fp / len(unknown_rows) if unknown_rows else 0.0,
            "false_unknown_rate": fn / len(answerable_rows) if answerable_rows else 0.0,
            "balanced_accuracy": (answerable_recall + unknown_recall) / 2.0,
        },
        "predictions": rows,
    }


def evaluate_checkpoint(
    *,
    checkpoint: str | Path,
    seed: int,
    device_name: str = "cpu",
    examples_per_fact_count: int = 24,
) -> dict[str, Any]:
    device = torch.device(device_name)
    candidate = next(item for item in generate_candidates() if item["candidate_id"] == "HIE-005")
    suite = build_suite(seed=seed, examples_per_fact_count=examples_per_fact_count)
    manifest = manifest_sha256(suite)
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if payload.get("schema_version") != "top30-fusion-checkpoint-v1":
        raise ValueError("unsupported fusion checkpoint schema")
    if payload.get("variant") != "F1" or int(payload.get("seed", -1)) != seed:
        raise ValueError("checkpoint variant or seed does not match evaluation request")

    outputs: dict[str, Any] = {}
    for variant in ("F1", "F2"):
        model = _candidate_model(candidate, "F1", seed)
        fusion_model = FactSlotFusionModel(model.language_model, variant=variant).to(device)
        fusion_model.load_state_dict(payload["state_dict"], strict=True)
        state_sha = _state_sha256(fusion_model)
        if state_sha != payload["final_state_sha256"]:
            raise AssertionError(f"{variant} loaded checkpoint hash mismatch")
        validation = _infer_split(fusion_model, suite["validation"], device, threshold=0.5)
        labels = [row["answerable"] for row in validation["predictions"]]
        scores = [row["route_probability"] for row in validation["predictions"]]
        calibration = _select_threshold(labels, scores)
        threshold = calibration["threshold"]
        split_results = {
            split: _infer_split(fusion_model, examples, device, threshold)
            for split, examples in suite.items()
            if split != "train"
        }
        outputs[variant] = {
            "checkpoint_state_sha256": state_sha,
            "threshold": calibration,
            "splits": split_results,
        }

    paired = {}
    for split in outputs["F1"]["splits"]:
        left = outputs["F1"]["splits"][split]["predictions"]
        right = outputs["F2"]["splits"][split]["predictions"]
        if [row["sample_id"] for row in left] != [row["sample_id"] for row in right]:
            raise AssertionError("F1/F2 evaluation rows are not paired")
        paired[split] = {
            "same_route_predictions": all(
                a["predicted_answerable"] == b["predicted_answerable"]
                for a, b in zip(left, right, strict=True)
            ),
            "same_slot_predictions": all(
                a["slot_index"] == b["slot_index"] for a, b in zip(left, right, strict=True)
            ),
            "same_route_probabilities": all(
                a["route_probability"] == b["route_probability"]
                for a, b in zip(left, right, strict=True)
            ),
            "f1_raw_em": outputs["F1"]["splits"][split]["metrics"]["raw_exact_match"],
            "f2_raw_em": outputs["F2"]["splits"][split]["metrics"]["raw_exact_match"],
        }
    return {
        "schema_version": "top30-fusion-evaluation-v1",
        "seed": seed,
        "candidate": "HIE-005",
        "manifest_sha256": manifest,
        "checkpoint": str(checkpoint),
        "checkpoint_state_sha256": payload["final_state_sha256"],
        "f1_f2_pairing": paired,
        "variants": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--examples-per-fact-count", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_checkpoint(
        checkpoint=args.checkpoint,
        seed=args.seed,
        device_name=args.device,
        examples_per_fact_count=args.examples_per_fact_count,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "COMPLETED",
        "seed": args.seed,
        "output": str(args.output),
        "f1_f2_pairing": result["f1_f2_pairing"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
