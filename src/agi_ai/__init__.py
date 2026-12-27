"""AGI-Foundatio research implementations.

Heavy PyTorch-backed model classes are imported lazily so lightweight data,
benchmark and tooling modules remain usable without the optional train extra.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "COGNITIVE_PARAMETER_BUDGET",
    "MEMORY_PARAMETER_BUDGET",
    "PARAMETER_BUDGET",
    "ACognitiveCore",
    "FoundationMemoryModel",
    "FoundationModel",
]


def __getattr__(name: str) -> Any:
    if name in {"PARAMETER_BUDGET", "FoundationModel"}:
        module = import_module(".foundation", __name__)
        return getattr(module, name)
    if name in {"MEMORY_PARAMETER_BUDGET", "FoundationMemoryModel"}:
        module = import_module(".foundation_memory", __name__)
        return getattr(module, name)
    if name in {"COGNITIVE_PARAMETER_BUDGET", "ACognitiveCore"}:
        module = import_module(".cognitive_core", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
