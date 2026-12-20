"""Synthetic address-channel probe for the ANC evidence-bank lookup primitive.

This checks archive/index contracts, not a trained language model or semantic
capability. Each note is assigned a known feature address; the probe measures
noisy-address retrieval and a binding-shuffle control on identical queries.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from agi_ai.anc_evidence_bank import ANCEvidenceBank


def run(seed: int, notes: int = 512, queries: int = 128, width: int = 64) -> dict:
    generator = torch.Generator().manual_seed(seed)
    keys = F.normalize(torch.randn(notes, width, generator=generator), dim=-1)
    bank = ANCEvidenceBank(capacity=notes, max_note_tokens=4)
    shuffled = ANCEvidenceBank(capacity=notes, max_note_tokens=4)
    permutation = torch.randperm(notes, generator=generator)
    for index in range(notes):
        token_pair = torch.tensor([index // 256, index % 256], dtype=torch.long)
        bank.write(token_pair, keys[index], keys[index], torch.zeros_like(keys[index]), position=index)
        shuffled.write(
            torch.tensor([int(permutation[index]) // 256, int(permutation[index]) % 256]),
            keys[index], keys[index], torch.zeros_like(keys[index]), position=index,
        )
    target = torch.randint(notes, (queries,), generator=generator)
    noise = torch.randn(queries, width, generator=generator) * 0.08
    query = F.normalize(keys[target] + noise, dim=-1)
    exact = 0
    shuffled_hits = 0
    random_hits = 0
    for i in range(queries):
        key = query[i]
        hits = bank.retrieve(key, key, torch.zeros_like(key), top_k=1)
        shuffled_hit = shuffled.retrieve(key, key, torch.zeros_like(key), top_k=1)
        exact += int(hits[0].note_id == int(target[i]))
        stored = shuffled.replay_tokens(shuffled_hit, separator_byte=None)
        decoded = int(stored[0]) * 256 + int(stored[1])
        shuffled_hits += int(decoded == int(target[i]))
        random_hits += int(torch.randint(notes, (), generator=generator) == target[i])
    return {
        "seed": seed,
        "notes": notes,
        "queries": queries,
        "feature_width": width,
        "noise_std": 0.08,
        "address_top1_accuracy": exact / queries,
        "shuffled_binding_exact_accuracy": shuffled_hits / queries,
        "random_note_exact_accuracy": random_hits / queries,
        "archive_storage_bytes": bank.estimated_storage_bytes,
        "evidence_scope": "synthetic_address_index_probe_not_model_capability",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--notes", type=int, default=512)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--width", type=int, default=64)
    args = parser.parse_args()
    if (
        args.notes < 2 or args.queries < 1 or args.width < 2
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("require notes>=2, queries>=1, width>=2, and unique seeds")
    reports = [run(seed, args.notes, args.queries, args.width) for seed in args.seeds]
    summary = {
        "schema_version": "anc-evidence-replay-probe-v1",
        "seeds": reports,
        "mean_address_top1": sum(row["address_top1_accuracy"] for row in reports) / len(reports),
        "mean_shuffled_binding_exact": sum(
            row["shuffled_binding_exact_accuracy"] for row in reports
        ) / len(reports),
        "mean_random_note_exact": sum(row["random_note_exact_accuracy"] for row in reports) / len(reports),
        "evidence_scope": "synthetic_address_index_probe_not_model_capability",
    }
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
