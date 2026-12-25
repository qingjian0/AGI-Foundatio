"""Minimal compositional copy task with shared train/OOD byte vocabulary."""
from __future__ import annotations

import random

from agi_ai.benchmark import TaskExample

_SYMBOLS = "ABCDEFGH"
_PREFIXES = ("P", "Q")


def build_copy_lookup_splits(seed: int, examples_per_split: int = 8):
    """Hold out prefix/symbol pairs while keeping every byte seen in training."""
    if not 2 <= examples_per_split <= len(_SYMBOLS) or examples_per_split % 2:
        raise ValueError("examples_per_split must be an even number in [2, 8]")
    values = list(_SYMBOLS[:examples_per_split])
    random.Random(seed).shuffle(values)
    boundary = examples_per_split // 2
    train = []
    ood = []
    for index, value in enumerate(values):
        train_prefix = _PREFIXES[0] if index < boundary else _PREFIXES[1]
        ood_prefix = _PREFIXES[1] if index < boundary else _PREFIXES[0]
        train.append(TaskExample(
            task="copy_lookup",
            split="train",
            prompt=f"{train_prefix}{value}|",
            target=value,
            metadata={"symbol": value, "prefix": train_prefix},
        ))
        ood.append(TaskExample(
            task="copy_lookup",
            split="ood",
            prompt=f"{ood_prefix}{value}|",
            target=value,
            metadata={"symbol": value, "prefix": ood_prefix},
        ))
    return train, ood
