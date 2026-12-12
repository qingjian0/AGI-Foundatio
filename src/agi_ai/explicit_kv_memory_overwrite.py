"""Candidate C slot memory with deterministic latest-write-wins semantics."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from agi_ai.explicit_kv_memory import MEMORY_WIDTH, ExplicitKVMemoryModel


class ExplicitKVOverwriteMemoryModel(ExplicitKVMemoryModel):
    """Explicit KV memory that replaces an existing slot for an identical key.

    A batched write must be append-only for every row or overwrite an existing
    slot for every row. Mixed append/overwrite batches are rejected so callers
    can group examples by write pattern instead of silently misaligning slots.
    """

    def write(self, memory: Tensor, key_ids: Tensor, value_ids: Tensor) -> Tensor:
        if memory.ndim != 4 or memory.shape[2:] != (2, MEMORY_WIDTH):
            raise ValueError("memory must have shape [batch, slots, 2, 32]")
        if key_ids.shape[0] != memory.shape[0] or value_ids.shape[0] != memory.shape[0]:
            raise ValueError("key/value batch dimensions must match memory")
        key_state = self._span_state(key_ids, "K")
        value_state = self._span_state(value_ids, "V")
        key = F.normalize(self.key_encoder(key_state), dim=-1)
        value = self.value_encoder(value_state)

        if memory.shape[1] > 0:
            matches = (memory[:, :, 0, :] == key.unsqueeze(1)).all(dim=-1)
            found = matches.any(dim=1)
            if bool(found.any()):
                if not bool(found.all()):
                    raise ValueError(
                        "batched writes must share append/overwrite behavior; "
                        "group rows by write pattern"
                    )
                slot_indices = matches.to(torch.int64).argmax(dim=1)
                selector = F.one_hot(
                    slot_indices, num_classes=memory.shape[1]
                ).to(torch.bool).unsqueeze(-1)
                updated_values = torch.where(
                    selector, value.unsqueeze(1), memory[:, :, 1, :]
                )
                return torch.stack((memory[:, :, 0, :], updated_values), dim=2)

        slot = torch.stack((key, value), dim=1).unsqueeze(1)
        return torch.cat((memory, slot), dim=1)
