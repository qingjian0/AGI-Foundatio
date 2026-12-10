"""Minimal deterministic single-symbol copy task for trainer-path sanity checks."""
from __future__ import annotations

import random

from agi_ai.benchmark import TaskExample

_TRAIN_SYMBOLS = "ABCDEFGHIJKLM"
_OOD_SYMBOLS = "NOPQRSTUVWXYZ"


def build_copy_lookup_splits(seed: int, examples_per_split: int = 8):
    """Build train/OOD examples with disjoint symbols and identical prompt syntax."""
    if not 1 <= examples_per_split <= 13:
        raise ValueError("examples_per_split must be in [1, 13]")
    train_values = random.Random(seed).sample(_TRAIN_SYMBOLS, examples_per_split)
    ood_values = random.Random(seed + 1_000_003).sample(_OOD_SYMBOLS, examples_per_split)

    def make(values: list[str], split: str) -> list[TaskExample]:
        return [
            TaskExample(
                task="copy_lookup",
                split=split,
                prompt=f"<COPY> source={value} <QUERY> copy source <ANSWER>",
                target=value,
                metadata={"symbol": value},
            )
            for value in values
        ]

    return make(train_values, "train"), make(ood_values, "ood")
