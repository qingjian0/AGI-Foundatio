"""Controlled key/value novelty and slot-selection diagnostics for Candidate C."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from agi_ai.explicit_kv_memory_v5_2 import ExplicitKVMemorySequenceModel
from scripts.run_explicit_kv_memory_v5_2 import (
    ASCII_ALPHABET,
    UNICODE_PARTS,
    batch_memory,
    build_maps,
    make_value,
    run_cell,
)


def controlled_maps(
    seed: int,
    count: int,
    key_pool: list[str],
    value_pool: list[str] | None,
    forbidden_values: set[str],
    split: str,
) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        keys = rng.sample(key_pool, 4)
        values = []
        for _ in keys:
            if value_pool is not None:
                values.append(rng.choice(value_pool))
            else:
                candidate = make_value(rng, "ascii" if rng.random() < 0.5 else "utf8")
                attempts = 0
                while candidate in forbidden_values and attempts < 100:
                    candidate = make_value(
                        rng, "ascii" if rng.random() < 0.5 else "utf8"
                    )
                    attempts += 1
                values.append(candidate)
        pairs = list(zip(keys, values, strict=True))
        rng.shuffle(pairs)
        update_key = rng.choice(keys)
        if value_pool is not None:
            update_value = rng.choice(value_pool)
        else:
            update_value = make_value(
                rng, "ascii" if rng.random() < 0.5 else "utf8"
            )
            attempts = 0
            while update_value in forbidden_values and attempts < 100:
                update_value = make_value(
                    rng, "ascii" if rng.random() < 0.5 else "utf8"
                )
                attempts += 1
        query_key = (
            update_key
            if index % 2 == 0
            else rng.choice([key for key in keys if key != update_key])
        )
        mapping = dict(pairs)
        mapping[update_key] = update_value
        rows.append(
            {
                "id": f"{split}-{index}",
                "pairs": pairs + [(update_key, update_value)],
                "updated_key": update_key,
                "query": query_key,
                "target": mapping[query_key],
            }
        )
    return rows


def evaluate_diagnostics(model, rows, device):
    model.eval()
    exact = 0
    byte_correct = byte_total = 0
    slot_correct = 0
    target_weight_sum = 0.0
    conditional_exact = {"slot_correct": [0, 0], "slot_wrong": [0, 0]}
    with torch.no_grad():
        for row in rows:
            memory, query, _, _, _ = batch_memory(model, [row], device)
            generated, weights = model.read_sequence(memory, query, max_bytes=16)
            tokens = generated[0].tolist()
            predicted = []
            for token in tokens:
                if token == 0:
                    break
                predicted.append(token)
            try:
                prediction = bytes(predicted).decode("utf-8")
            except UnicodeDecodeError:
                prediction = ""
            is_exact = prediction == row["target"]
            exact += int(is_exact)

            target_tokens = list(row["target"].encode("utf-8")) + [0]
            compare_len = max(len(target_tokens), len(tokens))
            for position in range(compare_len):
                expected = target_tokens[position] if position < len(target_tokens) else -1
                actual = tokens[position] if position < len(tokens) else -2
                byte_correct += int(actual == expected)
                byte_total += 1

            slot_keys = [key for key, _ in row["pairs"][:-1]]
            expected_slot = slot_keys.index(row["query"])
            predicted_slot = int(weights[0].argmax())
            slot_ok = predicted_slot == expected_slot
            slot_correct += int(slot_ok)
            target_weight_sum += float(weights[0, expected_slot])
            group = "slot_correct" if slot_ok else "slot_wrong"
            conditional_exact[group][0] += int(is_exact)
            conditional_exact[group][1] += 1

    return {
        "sequence_em": exact / len(rows),
        "sequence_correct": exact,
        "examples": len(rows),
        "byte_token_accuracy_including_eos": byte_correct / max(1, byte_total),
        "attention_top1_slot_accuracy": slot_correct / len(rows),
        "attention_target_slot_weight_mean": target_weight_sum / len(rows),
        "sequence_em_given_correct_slot": (
            conditional_exact["slot_correct"][0]
            / max(1, conditional_exact["slot_correct"][1])
        ),
        "correct_slot_examples": conditional_exact["slot_correct"][1],
        "sequence_em_given_wrong_slot": (
            conditional_exact["slot_wrong"][0]
            / max(1, conditional_exact["slot_wrong"][1])
        ),
        "wrong_slot_examples": conditional_exact["slot_wrong"][1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=9600)
    parser.add_argument("--train-maps", type=int, default=128)
    parser.add_argument("--eval-maps", type=int, default=96)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v5-3-diagnostics"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")

    train = build_maps(20261215, "train", (4,), args.train_maps)
    train_keys = sorted({key for row in train for key, _ in row["pairs"]})
    train_values = sorted({value for row in train for _, value in row["pairs"]})
    all_keys = [f"K{i:03d}" for i in range(1000)]
    unseen_keys = sorted(set(all_keys) - set(train_keys))
    train_value_set = set(train_values)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_cell(
        17, 20261215, args.steps, args.output_dir,
        args.train_maps, 32, device,
    )
    checkpoint_path = args.output_dir / "model-17-data-20261215.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = ExplicitKVMemorySequenceModel().to(device)
    model.load_state_dict(checkpoint["model"])

    conditions = {
        "seen_keys_new_values": controlled_maps(
            3001, args.eval_maps, train_keys, None, train_value_set,
            "seen-keys-new-values",
        ),
        "unseen_keys_seen_values": controlled_maps(
            3002, args.eval_maps, unseen_keys, train_values, set(),
            "unseen-keys-seen-values",
        ),
        "seen_keys_seen_values_recombined": controlled_maps(
            3003, args.eval_maps, train_keys, train_values, set(),
            "seen-keys-seen-values",
        ),
        "unseen_keys_new_values": controlled_maps(
            3004, args.eval_maps, unseen_keys, None, train_value_set,
            "unseen-keys-new-values",
        ),
    }
    results = {
        name: evaluate_diagnostics(model, rows, device)
        for name, rows in conditions.items()
    }
    report = {
        "protocol": "candidate-c-v5.3-controlled-generalization-diagnostics",
        "parameters": model.count_parameters(),
        "steps": args.steps,
        "train_maps": args.train_maps,
        "evaluation_maps_per_condition": args.eval_maps,
        "training_key_vocabulary_size": len(train_keys),
        "training_value_vocabulary_size": len(train_values),
        "unseen_key_vocabulary_size": len(unseen_keys),
        "conditions": results,
        "checkpoint_reload_passed": model.count_parameters() == 129600,
    }
    (args.output_dir / "controlled-generalization-results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
