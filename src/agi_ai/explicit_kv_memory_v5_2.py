"""Candidate C v5.2: tied-weight autoregressive byte sequence decoder."""
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from agi_ai.explicit_kv_memory import MEMORY_WIDTH
from agi_ai.explicit_kv_memory_overwrite import ExplicitKVOverwriteMemoryModel


class ExplicitKVMemorySequenceModel(ExplicitKVOverwriteMemoryModel):
    """v5.1 latest-write-wins memory with an EOS-trained byte decoder."""

    EOS_ID = 0
    MAX_DECODE_BYTES = 16

    def retrieve(
        self, memory: Tensor, query_ids: Tensor, read_mode: str = "learned"
    ) -> tuple[Tensor, Tensor]:
        if memory.ndim != 4 or memory.shape[2:] != (2, MEMORY_WIDTH):
            raise ValueError("memory must have shape [batch, slots, 2, 32]")
        if query_ids.ndim != 2 or query_ids.dtype != torch.long:
            raise ValueError("query IDs must be rank-2 torch.long")
        batch, slots = memory.shape[:2]
        if query_ids.shape[0] != batch:
            raise ValueError("query batch dimension must match memory")
        query_state = self._span_state(query_ids, "Q")
        if slots == 0 or read_mode in {"disabled", "no_write"}:
            weights = memory.new_zeros((batch, slots))
            value_state = self.value_encoder(query_state)
        else:
            query = F.normalize(self.query_encoder(query_state), dim=-1)
            keys, values = memory[:, :, 0, :], memory[:, :, 1, :]
            scores = torch.einsum("bd,bmd->bm", query, keys) * math.sqrt(MEMORY_WIDTH)
            if read_mode in {"learned", "shuffled_values"}:
                weights = torch.softmax(scores, dim=-1)
                if read_mode == "shuffled_values" and slots > 1:
                    values = values.roll(shifts=1, dims=1)
            elif read_mode in {"first_slot", "position_only"}:
                indices = torch.zeros(batch, dtype=torch.long, device=query_ids.device)
                weights = F.one_hot(indices, slots).to(memory.dtype)
            elif read_mode == "latest_slot":
                indices = torch.full(
                    (batch,), slots - 1, dtype=torch.long, device=query_ids.device
                )
                weights = F.one_hot(indices, slots).to(memory.dtype)
            elif read_mode in {"query_modulo_slot", "query_code_mod_slot", "random_read"}:
                # Hash the complete key; all generated keys share the K prefix.
                indices = torch.remainder(query_ids.sum(dim=1), slots)
                weights = F.one_hot(indices, slots).to(memory.dtype)
            else:
                raise ValueError(f"unsupported read mode: {read_mode}")
            retrieved = torch.einsum("bm,bmd->bd", weights, values)
            value_state = retrieved
        return self.value_decoder(value_state), weights

    def decode_teacher_forced(
        self, initial_state: Tensor, decoder_inputs: Tensor
    ) -> Tensor:
        """Produce [batch,time,256] logits from shifted right teacher inputs.

        Column zero is a start/pad sentinel. Column t>0 contains target byte
        t-1. The first output is predicted directly from retrieved memory.
        """
        if decoder_inputs.ndim != 2 or decoder_inputs.dtype != torch.long:
            raise ValueError("decoder_inputs must be rank-2 torch.long")
        if decoder_inputs.shape[0] != initial_state.shape[0]:
            raise ValueError("decoder input batch must match initial state")
        state = initial_state
        outputs = []
        for index in range(decoder_inputs.shape[1]):
            if index:
                previous = self.embedding(decoder_inputs[:, index])
                state = torch.tanh(previous + state + state @ self.recurrent.t())
            outputs.append(state @ self.embedding.weight.t())
        if not outputs:
            return initial_state.new_empty((initial_state.shape[0], 0, 256))
        return torch.stack(outputs, dim=1)

    def decode_greedy(
        self, initial_state: Tensor, max_bytes: int = MAX_DECODE_BYTES
    ) -> Tensor:
        if max_bytes < 1 or max_bytes > self.MAX_DECODE_BYTES:
            raise ValueError("max_bytes must be in [1, 16]")
        state = initial_state
        previous = None
        finished = torch.zeros(state.shape[0], dtype=torch.bool, device=state.device)
        generated = []
        for step in range(max_bytes + 1):
            if previous is not None:
                embedded = self.embedding(previous)
                state = torch.tanh(embedded + state + state @ self.recurrent.t())
            token = (state @ self.embedding.weight.t()).argmax(dim=-1)
            if step == max_bytes:
                token = torch.full_like(token, self.EOS_ID)
            token = torch.where(finished, torch.full_like(token, self.EOS_ID), token)
            generated.append(token)
            finished = finished | token.eq(self.EOS_ID)
            previous = token
            if bool(finished.all()):
                break
        return torch.stack(generated, dim=1)

    def read_sequence(
        self,
        memory: Tensor,
        query_ids: Tensor,
        max_bytes: int = MAX_DECODE_BYTES,
        read_mode: str = "learned",
    ) -> tuple[Tensor, Tensor]:
        initial, weights = self.retrieve(memory, query_ids, read_mode=read_mode)
        return self.decode_greedy(initial, max_bytes=max_bytes), weights
