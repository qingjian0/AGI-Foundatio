"""Executable PyTorch modules for compiled 100-candidate architecture graphs."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return x * scale.to(x.dtype) * self.weight


class AffineRMSNorm(nn.Module):
    """RMS normalization with affine scale and bias."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return x * scale.to(x.dtype) * self.weight + self.bias

class TransformerBlock(nn.Module):
    def __init__(
        self,
        width: int,
        ffn: int,
        relative_context: int | None = None,
        position: str = "rope",
        attention: str = "full",
        window: int | None = None,
        norm_kind: str = "layer",
    ) -> None:
        super().__init__()
        self.width, self.heads, self.head_dim = width, 4, width // 4
        self.position, self.attention, self.window = position, attention, window
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ffn_up, self.ffn_down = nn.Linear(width, ffn), nn.Linear(ffn, width)
        if norm_kind == "rms":
            self.norm1, self.norm2 = AffineRMSNorm(width), AffineRMSNorm(width)
        else:
            self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.relative_bias = nn.Parameter(torch.zeros(4, 2 * relative_context - 1)) if relative_context else None

    def _apply_rope(self, tensor: Tensor) -> Tensor:
        rotary_dim = self.head_dim - self.head_dim % 2
        if rotary_dim == 0:
            return tensor
        length = tensor.shape[-2]
        inv_freq = torch.exp(
            torch.arange(0, rotary_dim, 2, device=tensor.device, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0, device=tensor.device)) / rotary_dim)
        )
        angles = torch.arange(length, device=tensor.device, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
        cos, sin = angles.cos().to(tensor.dtype)[None, None], angles.sin().to(tensor.dtype)[None, None]
        paired = tensor[..., :rotary_dim].reshape(*tensor.shape[:-1], rotary_dim // 2, 2)
        even, odd = paired[..., 0], paired[..., 1]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
        if rotary_dim == self.head_dim:
            return rotated
        return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)

        def split(t: Tensor) -> Tensor:
            return t.view(batch, length, 4, self.head_dim).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)
        if self.position == "rope":
            q, k = self._apply_rope(q), self._apply_rope(k)
        positions = torch.arange(length, device=x.device)
        if self.attention == "linear":
            q_features, k_features = F.elu(q) + 1.0, F.elu(k) + 1.0
            if self.relative_bias is None:
                kv = torch.einsum("bhld,bhle->bhlde", k_features, v).cumsum(dim=2)
                key_sum = k_features.cumsum(dim=2)
                numerator = torch.einsum("bhld,bhlde->bhle", q_features, kv)
                denominator = torch.einsum("bhld,bhld->bhl", q_features, key_sum).clamp_min(1e-6)
                attn = numerator / denominator.unsqueeze(-1)
            else:
                # Learned per-head exponential distance decay preserves linear-time causal scan.
                decay = torch.sigmoid(self.relative_bias.mean(dim=-1)).view(1, self.heads, 1)
                kv_state = x.new_zeros((batch, self.heads, self.head_dim, self.head_dim))
                key_state = x.new_zeros((batch, self.heads, self.head_dim))
                outputs = []
                for position in range(length):
                    key_t, value_t = k_features[:, :, position], v[:, :, position]
                    kv_state = decay.unsqueeze(-1) * kv_state + key_t.unsqueeze(-1) * value_t.unsqueeze(-2)
                    key_state = decay * key_state + key_t
                    numerator = torch.einsum("bhd,bhde->bhe", q_features[:, :, position], kv_state)
                    denominator = torch.einsum("bhd,bhd->bh", q_features[:, :, position], key_state).clamp_min(1e-6)
                    outputs.append(numerator / denominator.unsqueeze(-1))
                attn = torch.stack(outputs, dim=2)
        else:
            scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            causal = positions[None, :] > positions[:, None]
            if self.attention == "local" and self.window is not None:
                causal = causal | ((positions[:, None] - positions[None, :]) >= self.window)
            if self.attention == "chunked":
                chunk_size = min(64, self.window or 64)
                causal = causal | ((positions[:, None] // chunk_size) != (positions[None, :] // chunk_size))
            scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
            if self.relative_bias is not None:
                radius = (self.relative_bias.shape[-1] - 1) // 2
                offsets = (positions[:, None] - positions[None, :]).clamp(-radius, radius)
                scores = scores + self.relative_bias[:, offsets + radius].unsqueeze(0)
            if self.position == "alibi":
                distance = (positions[:, None] - positions[None, :]).clamp_min(0).to(scores.dtype)
                slopes = torch.pow(torch.tensor(2.0, device=x.device, dtype=scores.dtype),
                    -8.0 * (torch.arange(self.heads, device=x.device, dtype=scores.dtype) + 1) / self.heads)
                scores = scores - slopes.view(1, self.heads, 1, 1) * distance.view(1, 1, length, length)
            attn = torch.softmax(scores, dim=-1) @ v
        attn = attn.transpose(1, 2).contiguous().view(batch, length, self.width)
        x = x + self.attn_out(attn)
        return x + self.ffn_down(F.silu(self.ffn_up(self.norm2(x))))


class SSMBlock(nn.Module):
    """Input-selective recurrent state scan with a causal local convolution."""

    def __init__(self, width: int, state_dim: int, kernel: int, scan_mode: str = "sequential", kind: str = "selective") -> None:
        super().__init__()
        self.in_proj = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.depthwise = nn.Conv1d(width, width, kernel, groups=width, bias=False, padding=kernel - 1)
        self.state_proj = nn.ModuleList(nn.Linear(width, state_dim, bias=False) for _ in range(3))
        self.scan_mode, self.kind = scan_mode, kind
        self.last_scan_steps = 0

    def forward(self, x: Tensor) -> Tensor:
        a, gate_input, skip = (layer(x) for layer in self.in_proj)
        conv = self.depthwise(x.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2)
        delta, drive, readout = (layer(x) for layer in self.state_proj)
        step = torch.sigmoid(delta)
        if self.kind == "gated":
            step = step * torch.sigmoid(gate_input.mean(dim=-1, keepdim=True))
        elif self.kind == "diagonal":
            step = step.mean(dim=-1, keepdim=True).expand_as(step)
        self.last_scan_steps = x.shape[1]
        if self.scan_mode == "parallel" and x.shape[1]:
            log_decay = torch.log((1.0 - step).clamp_min(1e-6))
            prefix = log_decay.cumsum(dim=1)
            log_weights = prefix[:, :, None, :] - prefix[:, None, :, :]
            positions = torch.arange(x.shape[1], device=x.device)
            causal = (positions[None, :] <= positions[:, None]).view(1, x.shape[1], x.shape[1], 1)
            # Mask future positions before exp: their positive log-weights can overflow,
            # and multiplying inf by a zero causal mask would produce NaNs.
            log_weights = log_weights.masked_fill(~causal, float("-inf"))
            weights = torch.exp(log_weights) * step[:, None, :, :]
            state_sequence = (weights * torch.tanh(drive)[:, None, :, :]).sum(dim=2)
            visible = (state_sequence * torch.tanh(readout)).mean(dim=-1, keepdim=True)
            gated = torch.sigmoid(gate_input) * torch.tanh(a + conv + visible)
            return x + gated + 0.1 * skip
        state = x.new_zeros((x.shape[0], delta.shape[-1]))
        outputs = []
        chunk = 64 if self.scan_mode == "chunked" else max(1, x.shape[1])
        for chunk_start in range(0, x.shape[1], chunk):
            chunk_end = min(x.shape[1], chunk_start + chunk)
            for position in range(chunk_start, chunk_end):
                state = (1.0 - step[:, position]) * state + step[:, position] * torch.tanh(drive[:, position])
                visible = (state * torch.tanh(readout[:, position])).mean(dim=-1, keepdim=True)
                gated = torch.sigmoid(gate_input[:, position]) * torch.tanh(
                    a[:, position] + conv[:, position] + visible
                )
                outputs.append(x[:, position] + gated + 0.1 * skip[:, position])
        return torch.stack(outputs, dim=1) if outputs else x


class MultiScaleRecurrent(nn.Module):
    """Parallel fast and half-rate recurrent state paths."""

    def __init__(self, width: int, depth: int, cell: str) -> None:
        super().__init__()
        recurrent = {"simple_rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.fast = recurrent(width, width, num_layers=depth, batch_first=True)
        self.slow = recurrent(width, width, num_layers=depth, batch_first=True)

    @staticmethod
    def _sequence(module: nn.Module, x: Tensor) -> Tensor:
        result = module(x)
        return result[0] if isinstance(result, tuple) else result

    def forward(self, x: Tensor) -> Tensor:
        fast_state = self._sequence(self.fast, x)
        slow_input = x[:, ::2]
        slow_state = self._sequence(self.slow, slow_input)
        slow_state = F.interpolate(
            slow_state.transpose(1, 2), size=x.shape[1], mode="nearest"
        ).transpose(1, 2)
        return 0.5 * (fast_state + slow_state)


class MemoryController(nn.Module):
    """Per-example memory with factor-controlled reads, writes, and consolidation."""

    def __init__(
        self,
        width: int,
        depth: int,
        hierarchical: bool = False,
        memory_slots: int = 64,
        memory_kind: str = "fifo",
        read_policy: str = "content",
        write_policy: str = "append",
        tiers: str = "working_episodic_long",
        consolidation: str = "none",
    ) -> None:
        super().__init__()
        if memory_kind not in {"fifo", "ring", "key_value"}:
            raise ValueError(f"unsupported memory kind: {memory_kind}")
        if read_policy not in {"content", "cosine", "top_k"}:
            raise ValueError(f"unsupported memory read policy: {read_policy}")
        if write_policy not in {"append", "gated"}:
            raise ValueError(f"unsupported memory write policy: {write_policy}")
        if tiers not in {"working_episodic", "working_episodic_long"}:
            raise ValueError(f"unsupported memory tiers: {tiers}")
        if consolidation not in {"none", "periodic", "gated"}:
            raise ValueError(f"unsupported consolidation policy: {consolidation}")
        self.controller = nn.GRU(width, width, num_layers=depth, batch_first=True)
        self.read_write = nn.ModuleList(
            nn.Linear(width, width) for _ in range(4 if hierarchical else 3)
        )
        self.memory_slots = max(1, memory_slots)
        self.width = width
        self.hierarchical = hierarchical
        self.memory_kind = memory_kind
        self.read_policy = read_policy
        self.write_policy = write_policy
        self.tiers = tiers
        self.consolidation = consolidation
        self.last_consolidation_events = 0
        self.last_memory_tier_sizes: tuple[int, int, int] = (0, 0, 0)

    def _retrieve(self, state: Tensor, values: Tensor, stored_keys: Tensor | None = None) -> Tensor:
        if values.shape[1] == 0:
            return torch.zeros_like(state)
        query = self.read_write[0](state)
        keys = stored_keys if stored_keys is not None else self.read_write[1](values)
        if self.read_policy == "cosine":
            query = F.normalize(query, dim=-1)
            keys = F.normalize(keys, dim=-1)
        scores = torch.einsum("bd,bmd->bm", query, keys) / (self.width ** 0.5)
        if self.memory_kind == "fifo":
            recency = torch.linspace(
                -0.05, 0.05, values.shape[1], device=values.device, dtype=values.dtype
            )
            scores = scores + recency.unsqueeze(0)
        top_k = min(4, values.shape[1])
        weights, indices = scores.topk(top_k, dim=-1)
        if self.read_policy == "top_k":
            weights = torch.full_like(weights, 1.0 / top_k)
        else:
            weights = torch.softmax(weights, dim=-1)
        selected = values.gather(1, indices.unsqueeze(-1).expand(-1, -1, values.shape[-1]))
        return torch.sum(selected * weights.unsqueeze(-1), dim=1)

    def _append(self, memory: Tensor, values: Tensor, capacity: int) -> Tensor:
        if capacity <= 0:
            return memory[:, :0]
        result = torch.cat((memory, values), dim=1)
        return result[:, -capacity:, :]

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        self.width = width
        memory_values = x.new_zeros((batch, 0, width))
        memory_keys = x.new_zeros((batch, 0, width))
        working = x.new_zeros((batch, 0, width))
        episodic = x.new_zeros((batch, 0, width))
        long_term = x.new_zeros((batch, 0, width))
        hidden = None
        ring_cursor = 0
        previous_working = working
        outputs = []
        self.last_consolidation_events = 0
        for position in range(length):
            current, hidden = self.controller(x[:, position : position + 1], hidden)
            state = current[:, 0]
            if self.hierarchical:
                visible_memory = torch.cat((long_term, episodic, working), dim=1)
                retrieved = self._retrieve(state, visible_memory)
            else:
                retrieved = self._retrieve(
                    state,
                    memory_values,
                    memory_keys if self.memory_kind == "key_value" else None,
                )
            state = state + retrieved
            write = self.read_write[2](state)
            if self.write_policy == "gated":
                gate_layer = self.read_write[3] if self.hierarchical else self.read_write[0]
                write_gate = torch.sigmoid(gate_layer(state))
                write = write_gate * write + (1.0 - write_gate) * state

            if self.hierarchical:
                evicted = previous_working[:, :1] if position >= 8 else None
                working = self._append(working, write.unsqueeze(1), 8)
                consolidated = None
                if evicted is not None:
                    if self.consolidation == "none":
                        consolidated = evicted
                    elif self.consolidation == "periodic" and (position + 1) % 4 == 0:
                        consolidated = working.mean(dim=1, keepdim=True)
                    elif self.consolidation == "gated":
                        gate = torch.sigmoid(self.read_write[3](state)).mean(dim=-1, keepdim=True)
                        if bool((gate > 0.5).any()):
                            consolidated = evicted * (gate > 0.5).to(evicted.dtype).unsqueeze(1)
                    if consolidated is not None:
                        long_capacity = (
                            max(0, self.memory_slots - 40)
                            if self.tiers == "working_episodic_long"
                            else 0
                        )
                        combined = torch.cat((episodic, consolidated), dim=1)
                        overflow = max(0, combined.shape[1] - 32)
                        if overflow:
                            oldest, episodic = combined[:, :overflow], combined[:, overflow:]
                            if long_capacity:
                                long_term = self._append(long_term, oldest, long_capacity)
                        else:
                            episodic = combined
                        self.last_consolidation_events += 1
                previous_working = working
            elif self.memory_kind == "ring":
                if memory_values.shape[1] < self.memory_slots:
                    memory_values = torch.cat((memory_values, write.unsqueeze(1)), dim=1)
                else:
                    memory_values = torch.cat(
                        (
                            memory_values[:, :ring_cursor],
                            write.unsqueeze(1),
                            memory_values[:, ring_cursor + 1 :],
                        ),
                        dim=1,
                    )
                    ring_cursor = (ring_cursor + 1) % self.memory_slots
            else:
                memory_values = self._append(
                    memory_values, write.unsqueeze(1), self.memory_slots
                )
                if self.memory_kind == "key_value":
                    key = self.read_write[1](state).unsqueeze(1)
                    memory_keys = self._append(memory_keys, key, self.memory_slots)
            outputs.append(state)
        self.last_memory_tier_sizes = (
            working.shape[1], episodic.shape[1], long_term.shape[1]
        )
        anchor = sum(parameter.sum() * 0.0 for parameter in self.parameters())
        return (torch.stack(outputs, dim=1) if outputs else x) + anchor


class RetrievalFusion(nn.Module):
    """Dense, sparse BM25-style, or hybrid retrieval followed by factorized fusion."""

    def __init__(
        self,
        width: int,
        learned: bool | None = None,
        cross_attention: bool | None = None,
        *,
        retriever_kind: str | None = None,
        index_kind: str = "dense",
        fusion_kind: str | None = None,
        depth: int = 1,
    ) -> None:
        super().__init__()
        if retriever_kind is None:
            retriever_kind = "learned" if learned else "bm25"
        if fusion_kind is None:
            fusion_kind = "cross_attention" if cross_attention else "gated"
        if retriever_kind not in {"learned", "bm25", "hybrid"}:
            raise ValueError(f"unsupported retriever: {retriever_kind}")
        if index_kind not in {"dense", "sparse", "hybrid"}:
            raise ValueError(f"unsupported retrieval index: {index_kind}")
        if fusion_kind not in {"cross_attention", "gated"}:
            raise ValueError(f"unsupported retrieval fusion: {fusion_kind}")
        self.retriever_kind = retriever_kind
        self.index_kind = index_kind
        self.fusion_kind = fusion_kind
        self.retriever = nn.Linear(width, width) if retriever_kind in {"learned", "hybrid"} else None
        if depth < 1:
            raise ValueError("retrieval fusion depth must be positive")
        self.depth = depth
        self.fusion_blocks = nn.ModuleList(
            nn.ModuleList(
                nn.Linear(width, width)
                for _ in range(4 if fusion_kind == "cross_attention" else 2)
            )
            for _ in range(depth)
        )
        self.last_retrieved_indices: tuple[tuple[int, ...], ...] = ()

    @property
    def fusion(self) -> nn.ModuleList:
        """Compatibility view of the first fusion layer."""
        return self.fusion_blocks[0]

    def _bm25_scores(
        self,
        query_token_ids: Tensor,
        sparse_index: Tensor,
        document_lengths: Tensor,
        inverse_document_frequency: Tensor,
    ) -> Tensor:
        query = F.one_hot(query_token_ids.clamp(0, 255), num_classes=256).sum(dim=1)
        query = query.to(dtype=sparse_index.dtype)
        average_length = document_lengths.float().mean().clamp_min(1.0)
        k1, b = 1.2, 0.75
        length_norm = k1 * (
            1.0 - b + b * document_lengths.to(sparse_index.dtype) / average_length
        )
        denominator = sparse_index + length_norm.unsqueeze(-1)
        term_scores = (
            inverse_document_frequency.unsqueeze(0)
            * sparse_index
            * (k1 + 1.0)
            / denominator.clamp_min(1e-6)
        )
        return query @ term_scores.transpose(0, 1)

    def forward(
        self,
        x: Tensor,
        retrieval_index: Tensor | None = None,
        sparse_index: Tensor | None = None,
        document_lengths: Tensor | None = None,
        inverse_document_frequency: Tensor | None = None,
        query_token_ids: Tensor | None = None,
    ) -> Tensor:
        result = self.retriever(x) if self.retriever is not None else x
        retrieved_context = torch.zeros_like(result)
        self.last_retrieved_indices = ()
        if retrieval_index is not None and retrieval_index.numel():
            index = F.normalize(retrieval_index.to(device=x.device, dtype=x.dtype), dim=-1)
            query = F.normalize(result, dim=-1)
            dense_scores = query @ index.transpose(0, 1)
            sparse_scores = None
            if (
                sparse_index is not None
                and sparse_index.numel()
                and document_lengths is not None
                and inverse_document_frequency is not None
                and query_token_ids is not None
            ):
                sparse_scores = self._bm25_scores(
                    query_token_ids,
                    sparse_index.to(device=x.device, dtype=x.dtype),
                    document_lengths.to(device=x.device),
                    inverse_document_frequency.to(device=x.device, dtype=x.dtype),
                )
                sparse_scores = sparse_scores.unsqueeze(1).expand(-1, x.shape[1], -1)

            use_sparse_only = self.index_kind == "sparse" or self.retriever_kind == "bm25"
            use_hybrid = self.index_kind == "hybrid" or self.retriever_kind == "hybrid"
            if sparse_scores is None:
                scores = dense_scores
            elif use_sparse_only:
                scores = sparse_scores
            elif use_hybrid:
                scores = dense_scores + sparse_scores
            else:
                scores = dense_scores
            top_k = min(4, index.shape[0])
            values, indices = scores.topk(top_k, dim=-1)
            weights = torch.softmax(values, dim=-1)
            retrieved = index[indices]
            retrieved_context = torch.sum(retrieved * weights.unsqueeze(-1), dim=-2)
            result = result + retrieved_context
            self.last_retrieved_indices = tuple(
                tuple(int(value) for value in row)
                for row in indices[:, -1, :].detach().cpu().tolist()
            )

        for fusion in self.fusion_blocks:
            if self.fusion_kind == "cross_attention":
                query = fusion[0](result)
                key = fusion[1](retrieved_context)
                value = fusion[2](retrieved_context)
                gate = torch.sigmoid(fusion[3](query + key))
                result = result + gate * torch.tanh(value)
            else:
                gate = torch.sigmoid(fusion[0](result + retrieved_context))
                value = torch.tanh(fusion[1](retrieved_context))
                result = result + gate * value
        return result

class IterativeCore(nn.Module):
    def __init__(self, width: int, refinement: str, adaptive: bool, steps: int) -> None:
        super().__init__()
        self.updates = nn.ModuleList(nn.Linear(width, width) for _ in range(6)) if refinement == "latent_recurrent" else nn.ModuleList(nn.Linear(width, width, bias=i < 5) for i in range(8))
        self.halting = nn.Linear(width, 1) if adaptive else None
        self.steps = steps
        self.last_executed_steps = 0
        self.last_sample_steps: tuple[int, ...] = ()

    def forward(self, x: Tensor) -> Tensor:
        state = x
        active = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        sample_steps = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        self.last_executed_steps = 0
        for _ in range(self.steps):
            active_indices = torch.where(active)[0]
            if active_indices.numel() == 0:
                break
            selected = state.index_select(0, active_indices)
            delta = selected
            for layer in self.updates:
                delta = torch.tanh(layer(delta))
            updated = selected + delta / self.steps
            if self.halting is not None:
                halt_probability = torch.sigmoid(self.halting(selected).mean(dim=(1, 2), keepdim=False)).view(-1, 1, 1)
                updated = halt_probability * selected + (1.0 - halt_probability) * delta
                active = active.clone()
                active[active_indices] = halt_probability.view(-1) < 0.5
            state = state.clone()
            state[active_indices] = updated
            sample_steps[active_indices] += 1
            self.last_executed_steps += 1
        anchor = sum(parameter.sum() * 0.0 for parameter in self.updates.parameters())
        if self.halting is not None:
            anchor = anchor + sum(parameter.sum() * 0.0 for parameter in self.halting.parameters())
        self.last_sample_steps = tuple(int(value) for value in sample_steps.detach().cpu().tolist())
        return state + anchor


class MoEBlock(nn.Module):
    """Token-choice or expert-choice sparse dispatch with optional load balancing."""

    def __init__(
        self, width: int, ffn: int, experts: int, top_k: int, balance: str = "aux_loss"
    ) -> None:
        super().__init__()
        if balance not in {"aux_loss", "expert_choice"}:
            raise ValueError(f"unsupported expert balance policy: {balance}")
        self.attention = nn.ModuleList(nn.Linear(width, width) for _ in range(4))
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, ffn), nn.SiLU(), nn.Linear(ffn, width))
            for _ in range(experts)
        )
        self.router, self.top_k = nn.Linear(width, experts), top_k
        self.balance = balance
        self.last_aux_loss: Tensor | None = None
        self.last_expert_loads: tuple[int, ...] = ()
        self.last_token_expert_counts: tuple[int, ...] = ()

    def forward(self, x: Tensor) -> Tensor:
        routed = x + sum(layer(x) for layer in self.attention) / 4
        flat = routed.reshape(-1, routed.shape[-1])
        probs = torch.softmax(self.router(flat), dim=-1)
        output = torch.zeros_like(flat)
        loads = [0 for _ in self.experts]
        token_counts = torch.zeros(flat.shape[0], dtype=torch.long, device=flat.device)
        if self.balance == "expert_choice":
            capacity = max(1, (flat.shape[0] * self.top_k + len(self.experts) - 1) // len(self.experts))
            for expert_id, expert in enumerate(self.experts):
                weights, token_ids = probs[:, expert_id].topk(min(capacity, flat.shape[0]))
                if token_ids.numel() == 0:
                    continue
                expert_output = expert(flat.index_select(0, token_ids))
                output = output.index_add(0, token_ids, expert_output * weights.unsqueeze(-1))
                loads[expert_id] = int(token_ids.numel())
                token_counts.index_add_(0, token_ids, torch.ones_like(token_ids))
            self.last_aux_loss = probs.sum() * 0.0
        else:
            weights, indices = probs.topk(min(self.top_k, len(self.experts)), dim=-1)
            for expert_id, expert in enumerate(self.experts):
                token_ids, route_ids = torch.where(indices == expert_id)
                if token_ids.numel() == 0:
                    continue
                expert_output = expert(flat.index_select(0, token_ids))
                weighted = expert_output * weights[token_ids, route_ids].unsqueeze(-1)
                output = output.index_add(0, token_ids, weighted)
                loads[expert_id] = int(token_ids.numel())
            token_counts.fill_(min(self.top_k, len(self.experts)))
            importance = probs.mean(dim=0)
            load_fraction = torch.tensor(loads, device=probs.device, dtype=probs.dtype)
            load_fraction = load_fraction / max(1, sum(loads))
            self.last_aux_loss = len(self.experts) * torch.sum(load_fraction * importance)
        self.last_expert_loads = tuple(loads)
        self.last_token_expert_counts = tuple(
            int(value) for value in token_counts.detach().cpu().tolist()
        )
        zero_anchor = sum(
            parameter.sum() * 0.0
            for expert in self.experts
            for parameter in expert.parameters()
        )
        return routed + output.view_as(routed) + zero_anchor

class MoEStack(nn.Module):
    """Depth-scaled stack of sparse MoE blocks."""

    def __init__(
        self, width: int, ffn: int, experts: int, top_k: int, balance: str, depth: int
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            MoEBlock(width, ffn, experts, top_k, balance=balance)
            for _ in range(depth)
        )
        self.last_aux_loss: Tensor | None = None
        self.last_expert_loads: tuple[int, ...] = ()
        self.last_token_expert_counts: tuple[int, ...] = ()

    @property
    def router(self) -> nn.Linear:
        return self.blocks[0].router

    @property
    def experts(self) -> nn.ModuleList:
        return self.blocks[0].experts

    @property
    def top_k(self) -> int:
        return self.blocks[0].top_k

    @property
    def balance(self) -> str:
        return self.blocks[0].balance

    def forward(self, x: Tensor) -> Tensor:
        auxiliary_losses = []
        aggregate_loads = [0 for _ in self.blocks[0].experts]
        aggregate_token_counts: list[int] = []
        for block in self.blocks:
            x = block(x)
            if block.last_aux_loss is not None:
                auxiliary_losses.append(block.last_aux_loss)
            for index, load in enumerate(block.last_expert_loads):
                aggregate_loads[index] += load
            if not aggregate_token_counts:
                aggregate_token_counts = list(block.last_token_expert_counts)
            else:
                aggregate_token_counts = [
                    left + right
                    for left, right in zip(aggregate_token_counts, block.last_token_expert_counts)
                ]
        self.last_token_expert_counts = tuple(aggregate_token_counts)
        self.last_aux_loss = (
            torch.stack(auxiliary_losses).mean()
            if auxiliary_losses
            else x.sum() * 0.0
        )
        self.last_expert_loads = tuple(aggregate_loads)
        return x


class HybridInterface(nn.Module):
    """Factor-specific two-projection interface for hybrid architecture branches."""

    def __init__(self, width: int, kind: str) -> None:
        super().__init__()
        supported = {
            "cross_attention",
            "segment_state",
            "retrieval_fusion",
            "gated_read_write",
            "latent_loop",
            "multi_tier_read",
        }
        if kind not in supported:
            raise ValueError(f"unsupported hybrid interface: {kind}")
        self.kind = kind
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        first = self.first(x)
        if self.kind == "cross_attention":
            second = self.second(x)
            return x + torch.tanh(first * torch.sigmoid(second))
        if self.kind == "segment_state":
            return x + torch.tanh(first) + 0.5 * torch.tanh(self.second(x))
        if self.kind == "retrieval_fusion":
            return x + torch.tanh(first + self.second(x))
        if self.kind == "gated_read_write":
            gate = torch.sigmoid(first)
            return gate * torch.tanh(self.second(x)) + (1.0 - gate) * x
        if self.kind == "latent_loop":
            state = x + torch.tanh(first)
            return state + torch.tanh(self.second(state))
        return x + 0.75 * torch.tanh(first) + 0.25 * torch.tanh(self.second(x))


class CompiledCandidateModel(nn.Module):
    def __init__(self, item: dict[str, Any]) -> None:
        super().__init__()
        graph = item["compiled_graph"]
        self.candidate_id, self.family, self.factors = item["candidate_id"], item["family"], item["factors"]
        self.width = int(graph["width"])
        self.context_length = int(graph["context_length"])
        w = self.width
        self.embedding = nn.Embedding(graph["input"]["vocab_size"], w)
        self.input_norm, self.output_norm = RMSNorm(w), RMSNorm(w)
        self.output_projection = nn.Linear(w, graph["output"]["vocab_size"], bias=False)
        slots = int(graph["runtime_state"].get("external_memory_slots", 0))
        self.register_buffer("external_memory", torch.zeros(slots, w), persistent=False)
        self.register_buffer("retrieval_index", torch.empty(0, w), persistent=False)
        self.register_buffer("retrieval_sparse_index", torch.empty(0, 256), persistent=False)
        self.register_buffer("retrieval_doc_lengths", torch.empty(0), persistent=False)
        self.register_buffer("retrieval_idf", torch.ones(256), persistent=False)
        self.core = self._build_core(graph)
        self.formula_parameter_count = int(graph["parameter_count"])
        self.last_executed_depth = 0
        self.last_sample_depths: tuple[int, ...] = ()
        self.last_token_depths: tuple[tuple[int, ...], ...] = ()

    def _build_core(self, graph: dict[str, Any]) -> nn.Module:
        family, w, depth = self.family, self.width, int(graph["depth"])
        ffn, factors = 4 * self.width, self.factors
        if family == "transformer":
            rel = graph["context_length"] if factors["position"] == "relative" else None
            return nn.Sequential(*(
                TransformerBlock(
                    w, ffn, rel, position=factors["position"],
                    attention=factors["attention"],
                    window=graph["context_length"] if factors["attention"] == "local" else None,
                    norm_kind=factors["norm"],
                )
                for _ in range(depth)
            ))
        if family == "recurrent":
            if factors["state"] == "multi_scale":
                return MultiScaleRecurrent(w, depth, factors["cell"])
            cls = {"simple_rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[factors["cell"]]
            return cls(w, w, num_layers=depth, batch_first=True, bias=True)
        if family in {"episodic_memory", "hierarchical_memory"}:
            return MemoryController(
                w,
                depth,
                hierarchical=family == "hierarchical_memory",
                memory_slots=int(graph["runtime_state"].get("external_memory_slots", 64)),
                memory_kind=factors.get("memory", "fifo"),
                read_policy=factors.get("read", "content"),
                write_policy=factors.get("write", "append"),
                tiers=factors.get("tiers", "working_episodic_long"),
                consolidation=factors.get("consolidation", "none"),
            )
        if family == "retrieval_augmented":
            return RetrievalFusion(
                w,
                retriever_kind=factors["retriever"],
                index_kind=factors["index"],
                fusion_kind=factors["fusion"],
                depth=depth,
            )
        if family == "state_space":
            return nn.Sequential(*(SSMBlock(w, max(8, w // 4), 4, factors["scan"], factors["ssm"]) for _ in range(depth)))
        if family == "iterative_reasoning":
            steps = {"shallow": 2, "medium": 4, "deep": 6}[factors["depth_profile"]]
            return IterativeCore(w, factors["refinement"], factors["halting"] == "adaptive", steps)
        if family == "dynamic_compute":
            return nn.ModuleDict({
                "blocks": nn.ModuleList(TransformerBlock(w, ffn) for _ in range(depth)),
                "gate": nn.Linear(w, w),
            })
        if family == "mixture_of_experts":
            return MoEStack(
                w,
                ffn,
                int(factors["experts"]),
                1 if factors["router"] == "top_1" else 2,
                factors["balance"],
                depth,
            )
        if family == "hybrid":
            combo = factors["combination"]
            interface = HybridInterface(w, factors["interface"])
            if combo == "ssm_plus_retrieval":
                modules = [*(SSMBlock(w, max(8, w // 4), 4) for _ in range(depth)), RetrievalFusion(
                    w, retriever_kind="learned", index_kind="dense",
                    fusion_kind="cross_attention",
                ), interface]
            elif combo in {"transformer_plus_episodic", "transformer_plus_gated_memory"}:
                modules = [
                    *(TransformerBlock(w, ffn) for _ in range(depth)),
                    MemoryController(
                        w, depth,
                        memory_slots=int(graph["runtime_state"].get("external_memory_slots", 64)),
                        memory_kind="fifo" if combo == "transformer_plus_episodic" else "ring",
                        read_policy="content" if combo == "transformer_plus_episodic" else "cosine",
                        write_policy="append" if combo == "transformer_plus_episodic" else "gated",
                    ),
                    interface,
                ]
            elif combo == "transformer_plus_gru":
                modules = [*(TransformerBlock(w, ffn) for _ in range(depth)), nn.GRU(w, w, batch_first=True), interface]
            elif combo == "transformer_plus_iterative_reasoner":
                modules = [*(TransformerBlock(w, ffn) for _ in range(depth)), nn.Sequential(*(nn.Linear(w, w) for _ in range(6))), interface]
            elif combo == "gru_plus_hierarchical_memory":
                modules = [
                    nn.GRU(w, w, num_layers=depth, batch_first=True),
                    MemoryController(
                        w, depth, hierarchical=True,
                        memory_slots=int(graph["runtime_state"].get("external_memory_slots", 40)),
                        tiers="working_episodic_long",
                        consolidation="gated",
                    ),
                    interface,
                ]
            else:
                raise ValueError(f"unsupported hybrid: {combo}")
            return nn.ModuleList(modules)
        raise ValueError(f"unsupported family: {family}")

    def set_retrieval_index(
        self, vectors: Tensor, token_documents: list[bytes | Tensor] | None = None
    ) -> None:
        """Set dense document vectors and an optional byte-token BM25 index."""
        if vectors.ndim != 2 or vectors.shape[1] != self.width:
            raise ValueError(f"retrieval index must have shape [documents, {self.width}]")
        device = self.embedding.weight.device
        dtype = self.embedding.weight.dtype
        self.retrieval_index = vectors.detach().to(device=device, dtype=dtype)
        if token_documents is None:
            self.retrieval_sparse_index = torch.empty((0, 256), device=device, dtype=dtype)
            self.retrieval_doc_lengths = torch.empty(0, device=device, dtype=dtype)
            self.retrieval_idf = torch.ones(256, device=device, dtype=dtype)
            return
        if len(token_documents) != vectors.shape[0]:
            raise ValueError("token_documents must align one-to-one with retrieval vectors")
        rows = []
        for document in token_documents:
            tokens = (
                torch.tensor(list(document), device=device, dtype=torch.long)
                if isinstance(document, bytes)
                else torch.as_tensor(document, device=device, dtype=torch.long).flatten()
            )
            rows.append(torch.bincount(tokens.clamp(0, 255), minlength=256).to(dtype))
        term_frequency = torch.stack(rows) if rows else torch.empty((0, 256), device=device, dtype=dtype)
        document_frequency = (term_frequency > 0).sum(dim=0).to(dtype)
        document_count = max(1, term_frequency.shape[0])
        inverse_document_frequency = torch.log(
            1.0 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        self.retrieval_sparse_index = term_frequency
        self.retrieval_doc_lengths = term_frequency.sum(dim=1)
        self.retrieval_idf = inverse_document_frequency

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def auxiliary_loss(self) -> Tensor:
        if self.family == "mixture_of_experts" and self.core.last_aux_loss is not None:
            return self.core.last_aux_loss
        return self.embedding.weight.new_zeros(())

    def _forward_dynamic(self, x: Tensor) -> Tensor:
        blocks = self.core["blocks"]
        gate = self.core["gate"]
        policy = self.factors["policy"]
        gate_kind = self.factors["gate"]
        batch, length, _ = x.shape
        active_samples = torch.ones(batch, dtype=torch.bool, device=x.device)
        active_tokens = torch.ones((batch, length), dtype=torch.bool, device=x.device)
        sample_depths = torch.zeros(batch, dtype=torch.long, device=x.device)
        token_depths = torch.zeros((batch, length), dtype=torch.long, device=x.device)
        self.last_executed_depth = 0

        for index, block in enumerate(blocks):
            if policy == "fixed_depth":
                active_samples = torch.ones_like(active_samples)
                active_tokens = torch.ones_like(active_tokens)
            elif index > 0 and gate_kind == "token_router":
                active_tokens = torch.sigmoid(gate(x).mean(dim=-1)) >= 0.5
                if not bool(active_tokens.any()):
                    break
            elif index > 0 and gate_kind in {"early_exit", "update"}:
                active_samples = torch.sigmoid(gate(x).mean(dim=(1, 2))) >= 0.5
                if not bool(active_samples.any()):
                    break

            if gate_kind == "token_router" and policy == "adaptive_depth":
                if index == 0:
                    active_tokens = torch.ones_like(active_tokens)
                selected = x[active_tokens]
                if selected.numel() == 0:
                    break
                updated = block(selected.unsqueeze(1)).squeeze(1)
                x = x.clone()
                x[active_tokens] = updated
                token_depths[active_tokens] += 1
                sample_depths = token_depths.max(dim=1).values
            else:
                selected = x[active_samples]
                updated = block(selected)
                if gate_kind == "update":
                    update_gate = torch.sigmoid(gate(selected).mean(dim=(1, 2))).view(-1, 1, 1)
                    updated = update_gate * updated + (1.0 - update_gate) * selected
                elif gate_kind == "retain_write":
                    write_gate = torch.sigmoid(gate(selected))
                    updated = write_gate * updated + (1.0 - write_gate) * selected
                x = x.clone()
                x[active_samples] = updated
                sample_depths[active_samples] += 1
                token_depths[active_samples] += 1
            self.last_executed_depth += 1

        self.last_sample_depths = tuple(
            int(value) for value in sample_depths.detach().cpu().tolist()
        )
        self.last_token_depths = tuple(
            tuple(int(value) for value in row)
            for row in token_depths.detach().cpu().tolist()
        )
        zero_anchor = sum(parameter.sum() * 0.0 for block in blocks for parameter in block.parameters())
        zero_anchor = zero_anchor + sum(parameter.sum() * 0.0 for parameter in gate.parameters())
        return x + zero_anchor

    def forward_hidden(
        self,
        input_ids: Tensor,
        *,
        input_embedding_additions: Tensor | None = None,
    ) -> Tensor:
        if input_ids.shape[1] > self.context_length:
            input_ids = input_ids[:, -self.context_length :]
            if input_embedding_additions is not None:
                input_embedding_additions = input_embedding_additions[
                    :, -self.context_length :
                ]
        embedded = self.embedding(input_ids)
        if input_embedding_additions is not None:
            if input_embedding_additions.shape != embedded.shape:
                raise ValueError(
                    "input_embedding_additions must match embedded input dimensions"
                )
            embedded = embedded + input_embedding_additions.to(
                device=embedded.device, dtype=embedded.dtype
            )
        x = self.input_norm(embedded)
        if self.family == "recurrent":
            result = self.core(x)
            x = result[0] if isinstance(result, tuple) else result
        elif self.family == "dynamic_compute":
            x = self._forward_dynamic(x)
        elif self.family == "hybrid":
            for module in self.core:
                result = (
                    module(
                        x,
                        self.retrieval_index,
                        self.retrieval_sparse_index,
                        self.retrieval_doc_lengths,
                        self.retrieval_idf,
                        input_ids,
                    )
                    if isinstance(module, RetrievalFusion)
                    else module(x)
                )
                x = result[0] if isinstance(result, tuple) else result
        elif self.family == "retrieval_augmented":
            x = self.core(
                x,
                self.retrieval_index,
                self.retrieval_sparse_index,
                self.retrieval_doc_lengths,
                self.retrieval_idf,
                input_ids,
            )
        else:
            x = self.core(x)
        return x


    def forward(self, input_ids: Tensor) -> Tensor:
        """Return byte logits; the hidden-state path is exposed for fusion wrappers."""
        hidden = self.forward_hidden(input_ids)
        return self.output_projection(self.output_norm(hidden))

def instantiate_candidate(item: dict[str, Any]) -> CompiledCandidateModel:
    return CompiledCandidateModel(item)
