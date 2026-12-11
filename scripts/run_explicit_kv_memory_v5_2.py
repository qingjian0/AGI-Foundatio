"""Train and evaluate Candidate C v5.2 on variable-length ASCII/UTF-8 values."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from agi_ai.explicit_kv_memory_v5_2 import ExplicitKVMemorySequenceModel

CONTROL_MODES = (
    "shuffled_values", "first_slot", "latest_slot",
    "query_modulo_slot", "disabled", "no_write",
)
ASCII_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
UNICODE_PARTS = (
    "東京", "猫", "青空", "雪", "大阪", "你好", "世界",
    "é", "ñ", "かな", "京都", "花火",
)


def digest(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def make_value(rng: random.Random, kind: str) -> str:
    if kind == "ascii":
        size = rng.randint(2, 16)
        return "".join(rng.choice(ASCII_ALPHABET) for _ in range(size))
    value = ""
    for _ in range(rng.randint(1, 5)):
        candidate = value + rng.choice(UNICODE_PARTS)
        if len(candidate.encode("utf-8")) > 16:
            break
        value = candidate
    return value


def make_map(rng: random.Random, fact_count: int, split: str, index: int) -> dict:
    keys = [f"K{i:03d}" for i in rng.sample(range(1000), fact_count)]
    values = [
        make_value(rng, "ascii" if rng.random() < 0.5 else "utf8")
        for _ in keys
    ]
    pairs = list(zip(keys, values, strict=True))
    rng.shuffle(pairs)
    update_key = rng.choice(keys)
    update_value = make_value(
        rng, "ascii" if rng.random() < 0.5 else "utf8"
    )
    write_events = pairs + [(update_key, update_value)]
    # Stratify query types: half target the updated key, half an untouched key.
    query_key = (
        update_key if index % 2 == 0
        else rng.choice([key for key in keys if key != update_key])
    )
    mapping = dict(pairs)
    mapping[update_key] = update_value
    return {
        "id": f"{split}-{fact_count}-{index}",
        "pairs": write_events,
        "updated_key": update_key,
        "query": query_key,
        "target": mapping[query_key],
        "hash": digest(sorted(mapping.items())),
    }


def build_maps(
    seed: int, split: str, fact_counts: tuple[int, ...], count: int
) -> list[dict]:
    rng = random.Random(seed)
    return [
        make_map(rng, facts, split, index)
        for facts in fact_counts
        for index in range(count)
    ]


def batch_memory(model, maps, device, write_enabled=True):
    batch = len(maps)
    memory = model.empty_memory(batch, device)
    write_counts = {len(row["pairs"]) for row in maps}
    if write_enabled and len(write_counts) != 1:
        raise ValueError("batch rows must have the same number of write events")
    write_total = next(iter(write_counts)) if write_enabled else 0
    for write_index in range(write_total):
        events = [row["pairs"][write_index] for row in maps]
        keys = torch.tensor(
            [[ord(char) for char in item[0]] for item in events],
            dtype=torch.long, device=device,
        )
        raw_values = [list(item[1].encode("utf-8")) for item in events]
        if any(len(raw) > 16 for raw in raw_values):
            raise ValueError("value exceeds the 16-byte payload limit")
        # Fixed-width padding makes each value representation batch-invariant.
        values = torch.zeros((batch, 16), dtype=torch.long, device=device)
        for row_index, raw in enumerate(raw_values):
            values[row_index, :len(raw)] = torch.tensor(
                raw, dtype=torch.long, device=device
            )
        memory = model.write(memory, keys, values)

    query = torch.tensor(
        [[ord(char) for char in row["query"]] for row in maps],
        dtype=torch.long, device=device,
    )
    target_bytes = [
        list(row["target"].encode("utf-8")) + [0] for row in maps
    ]
    max_len = max(map(len, target_bytes))
    targets = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    inputs = torch.zeros_like(targets)
    mask = torch.zeros((batch, max_len), dtype=torch.bool, device=device)
    for index, sequence in enumerate(target_bytes):
        targets[index, :len(sequence)] = torch.tensor(
            sequence, dtype=torch.long, device=device
        )
        mask[index, :len(sequence)] = True
        if len(sequence) > 1:
            inputs[index, 1:len(sequence)] = torch.tensor(
                sequence[:-1], dtype=torch.long, device=device
            )
    return memory, query, inputs, targets, mask


def evaluate(model, maps, device, mode="learned", batch_size=16):
    model.eval()
    exact = total = 0
    by_kind = {"ascii": [0, 0], "utf8": [0, 0]}
    by_length = {}
    by_query_type = {"updated_key": [0, 0], "untouched_key": [0, 0]}
    with torch.no_grad():
        for facts in sorted({len(row["pairs"]) for row in maps}):
            subset = [row for row in maps if len(row["pairs"]) == facts]
            for start in range(0, len(subset), batch_size):
                rows = subset[start:start + batch_size]
                memory, query, _, _, _ = batch_memory(
                    model, rows, device, write_enabled=(mode != "no_write")
                )
                read_mode = "learned" if mode == "no_write" else mode
                generated, _ = model.read_sequence(
                    memory, query, max_bytes=16, read_mode=read_mode
                )
                for row, tokens in zip(rows, generated.tolist(), strict=True):
                    decoded = []
                    for token in tokens:
                        if token == 0:
                            break
                        decoded.append(token)
                    try:
                        prediction = bytes(decoded).decode("utf-8")
                    except UnicodeDecodeError:
                        prediction = ""
                    correct = prediction == row["target"]
                    exact += int(correct)
                    total += 1
                    kind = "ascii" if row["target"].isascii() else "utf8"
                    by_kind[kind][0] += int(correct)
                    by_kind[kind][1] += 1
                    query_type = (
                        "updated_key"
                        if row["query"] == row["updated_key"]
                        else "untouched_key"
                    )
                    by_query_type[query_type][0] += int(correct)
                    by_query_type[query_type][1] += 1
                    length = len(row["target"].encode("utf-8"))
                    bucket = by_length.setdefault(str(length), [0, 0])
                    bucket[0] += int(correct)
                    bucket[1] += 1
    return {
        "exact_match": exact / max(1, total),
        "correct": exact,
        "examples": total,
        "by_query_type": {
            key: {
                "exact_match": value[0] / max(1, value[1]),
                "correct": value[0], "count": value[1],
            }
            for key, value in by_query_type.items()
        },
        "by_encoding": {
            key: {
                "exact_match": value[0] / max(1, value[1]),
                "correct": value[0], "count": value[1],
            }
            for key, value in by_kind.items()
        },
        "by_utf8_byte_length": {
            key: {
                "exact_match": value[0] / value[1],
                "correct": value[0], "count": value[1],
            }
            for key, value in sorted(
                by_length.items(), key=lambda item: int(item[0])
            )
        },
    }


def run_cell(
    model_seed, data_seed, steps, output_dir,
    train_count, ood_count, device,
):
    torch.manual_seed(model_seed)
    rng = random.Random(data_seed)
    train = build_maps(data_seed, "train", (4,), train_count)
    ood = build_maps(data_seed + 900001, "ood", (2, 4, 8), ood_count)
    train_hashes = {row["hash"] for row in train}
    ood_hashes = {row["hash"] for row in ood}
    if not train_hashes.isdisjoint(ood_hashes):
        raise RuntimeError("train/OOD final-map hash collision")
    model = ExplicitKVMemorySequenceModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    started = time.perf_counter()
    model.train()
    first_training_loss = None
    recent_training_losses = []
    for step in range(steps):
        batch = [train[rng.randrange(len(train))] for _ in range(16)]
        memory, query, inputs, targets, mask = batch_memory(model, batch, device)
        initial, _ = model.retrieve(memory, query)
        logits = model.decode_teacher_forced(initial, inputs)
        losses = F.cross_entropy(
            logits.transpose(1, 2), targets, reduction="none"
        )
        loss = (losses * mask).sum() / mask.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_value = float(loss.detach())
        if first_training_loss is None:
            first_training_loss = loss_value
        recent_training_losses.append(loss_value)
        if len(recent_training_losses) > 100:
            recent_training_losses.pop(0)

    train_metrics = evaluate(model, train, device)
    ood_metrics = evaluate(model, ood, device)
    controls = {
        mode: evaluate(model, ood, device, mode)
        for mode in CONTROL_MODES
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"model-{model_seed}-data-{data_seed}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_seed": model_seed,
            "data_seed": data_seed,
        },
        checkpoint,
    )
    payload = {
        "model_seed": model_seed,
        "data_seed": data_seed,
        "parameters": model.count_parameters(),
        "steps": steps,
        "train_query_exposures": steps * 16,
        "mean_query_exposures_per_train_map": steps * 16 / len(train),
        "first_training_loss": first_training_loss,
        "final_training_loss": loss_value,
        "last_100_training_loss_mean": sum(recent_training_losses) / len(recent_training_losses),
        "train": train_metrics,
        "ood": ood_metrics,
        "controls": controls,
        "train_map_hashes": sorted(train_hashes),
        "ood_map_hashes": sorted(ood_hashes),
        "checkpoint": checkpoint.name,
        "elapsed_seconds": time.perf_counter() - started,
    }
    loaded = torch.load(checkpoint, map_location=device, weights_only=True)
    replica = ExplicitKVMemorySequenceModel().to(device)
    replica.load_state_dict(loaded["model"])
    if replica.count_parameters() != 129600:
        raise RuntimeError("checkpoint parameter count mismatch")
    payload["checkpoint_reload_passed"] = True
    (output_dir / f"result-{model_seed}-{data_seed}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument(
        "--data-seeds", nargs="+", type=int,
        default=[20261215, 20261216, 20261217],
    )
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--train-maps", type=int, default=128)
    parser.add_argument("--ood-maps", type=int, default=32)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/candidate-c-v5-2"),
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for data_seed in args.data_seeds:
        for model_seed in args.model_seeds:
            results.append(
                run_cell(
                    model_seed, data_seed, args.steps, args.output_dir,
                    args.train_maps, args.ood_maps, device,
                )
            )
    summary = {
        "protocol": "candidate-c-v5.2-multibyte-pilot",
        "cell_count": len(results),
        "parameter_budget": 129600,
        "mean_ood_exact_match": statistics.fmean(
            row["ood"]["exact_match"] for row in results
        ),
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps({
            "cell_count": len(results),
            "mean_ood_exact_match": summary["mean_ood_exact_match"],
        }),
        flush=True,
    )


if __name__ == "__main__":
    main()
