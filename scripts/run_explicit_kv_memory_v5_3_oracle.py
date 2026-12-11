"""Oracle decomposition of Candidate C v5.3 retrieval and byte decoding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from agi_ai.explicit_kv_memory_v5_2 import ExplicitKVMemorySequenceModel
from scripts.run_explicit_kv_memory_v5_2 import batch_memory, build_maps, run_cell
from scripts.run_explicit_kv_memory_v5_3_diagnostics import controlled_maps


def decode_metrics(model, initial_state, target: str) -> dict:
    generated = model.decode_greedy(initial_state, max_bytes=16)[0].tolist()
    predicted = []
    for token in generated:
        if token == 0:
            break
        predicted.append(token)
    try:
        prediction = bytes(predicted).decode("utf-8")
    except UnicodeDecodeError:
        prediction = ""
    target_tokens = list(target.encode("utf-8")) + [0]
    compare_len = max(len(target_tokens), len(generated))
    correct = 0
    for index in range(compare_len):
        expected = target_tokens[index] if index < len(target_tokens) else -1
        actual = generated[index] if index < len(generated) else -2
        correct += int(actual == expected)
    return {
        "exact": prediction == target,
        "byte_correct": correct,
        "byte_total": compare_len,
        "eos_correct": int(len(generated) > len(target.encode("utf-8")) and generated[len(target.encode("utf-8"))] == 0),
    }


def evaluate_oracles(model, rows, device) -> dict:
    totals = {
        mode: {"exact": 0, "examples": 0, "byte_correct": 0, "byte_total": 0, "eos_correct": 0}
        for mode in ("learned_attention", "oracle_slot", "oracle_value")
    }
    model.eval()
    with torch.no_grad():
        for row in rows:
            memory, query, _, _, _ = batch_memory(model, [row], device)
            learned_state, _ = model.retrieve(memory, query)
            outputs = {"learned_attention": learned_state}

            initial_keys = [key for key, _ in row["pairs"][:-1]]
            expected_slot = initial_keys.index(row["query"])
            key_ids = torch.tensor([[ord(c) for c in row["query"]]], dtype=torch.long, device=device)
            expected_key = F.normalize(model.key_encoder(model._span_state(key_ids, "K")), dim=-1)
            if not torch.allclose(memory[0, expected_slot, 0], expected_key[0], atol=1e-6, rtol=1e-6):
                raise AssertionError("oracle slot index does not match the stored query key")

            oracle_slot_value = memory[:, expected_slot, 1, :]
            outputs["oracle_slot"] = model.value_decoder(oracle_slot_value)

            target_ids = torch.zeros((1, 16), dtype=torch.long, device=device)
            target_bytes = list(row["target"].encode("utf-8"))
            target_ids[0, :len(target_bytes)] = torch.tensor(
                target_bytes, dtype=torch.long, device=device
            )
            oracle_value_state = model.value_encoder(model._span_state(target_ids, "V"))
            outputs["oracle_value"] = model.value_decoder(oracle_value_state)

            for mode, state in outputs.items():
                item = decode_metrics(model, state, row["target"])
                total = totals[mode]
                total["exact"] += int(item["exact"])
                total["examples"] += 1
                total["byte_correct"] += item["byte_correct"]
                total["byte_total"] += item["byte_total"]
                total["eos_correct"] += item["eos_correct"]

    return {
        mode: {
            "sequence_em": value["exact"] / value["examples"],
            "sequence_correct": value["exact"],
            "examples": value["examples"],
            "byte_token_accuracy_including_eos": value["byte_correct"] / max(1, value["byte_total"]),
            "eos_accuracy": value["eos_correct"] / value["examples"],
        }
        for mode, value in totals.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=9600)
    parser.add_argument("--train-maps", type=int, default=128)
    parser.add_argument("--eval-maps", type=int, default=96)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/v5-3-oracle"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")

    train = build_maps(20261215, "train", (4,), args.train_maps)
    train_keys = sorted({key for row in train for key, _ in row["pairs"]})
    train_values = sorted({value for row in train for _, value in row["pairs"]})
    unseen_keys = sorted({f"K{i:03d}" for i in range(1000)} - set(train_keys))
    train_value_set = set(train_values)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_cell(17, 20261215, args.steps, args.output_dir, args.train_maps, 32, device)
    checkpoint = torch.load(
        args.output_dir / "model-17-data-20261215.pt",
        map_location=device,
        weights_only=True,
    )
    model = ExplicitKVMemorySequenceModel().to(device)
    model.load_state_dict(checkpoint["model"])

    conditions = {
        "seen_keys_new_values": controlled_maps(3001, args.eval_maps, train_keys, None, train_value_set, "seen-keys-new-values"),
        "unseen_keys_seen_values": controlled_maps(3002, args.eval_maps, unseen_keys, train_values, set(), "unseen-keys-seen-values"),
        "seen_keys_seen_values_recombined": controlled_maps(3003, args.eval_maps, train_keys, train_values, set(), "seen-keys-seen-values"),
        "unseen_keys_new_values": controlled_maps(3004, args.eval_maps, unseen_keys, None, train_value_set, "unseen-keys-new-values"),
    }
    results = {
        name: evaluate_oracles(model, rows, device)
        for name, rows in conditions.items()
    }
    report = {
        "protocol": "candidate-c-v5.3-oracle-retrieval-decoder-decomposition",
        "parameters": model.count_parameters(),
        "steps": args.steps,
        "train_maps": args.train_maps,
        "evaluation_maps_per_condition": args.eval_maps,
        "training_key_vocabulary_size": len(train_keys),
        "training_value_vocabulary_size": len(train_values),
        "checkpoint_reload_passed": model.count_parameters() == 129600,
        "conditions": results,
    }
    (args.output_dir / "oracle-decomposition-results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
