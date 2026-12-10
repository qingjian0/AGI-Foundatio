"""AGI-Foundatio research implementations.

Model classes are loaded lazily so lightweight corpus utilities do not import PyTorch.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "MEMORY_PARAMETER_BUDGET",
    "PARAMETER_BUDGET",
    "FoundationMemoryModel",
    "FoundationModel",
]


def __getattr__(name: str) -> Any:
    if name in {"PARAMETER_BUDGET", "FoundationModel"}:
        from .foundation import PARAMETER_BUDGET, FoundationModel

        return {"PARAMETER_BUDGET": PARAMETER_BUDGET, "FoundationModel": FoundationModel}[name]
    if name in {"MEMORY_PARAMETER_BUDGET", "FoundationMemoryModel"}:
        from .foundation_memory import MEMORY_PARAMETER_BUDGET, FoundationMemoryModel

        return {
            "MEMORY_PARAMETER_BUDGET": MEMORY_PARAMETER_BUDGET,
            "FoundationMemoryModel": FoundationMemoryModel,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
