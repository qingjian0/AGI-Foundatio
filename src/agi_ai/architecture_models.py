"""Executable causal-LM adapters for the ten AGI-100M architecture families.

These are research reference implementations, not optimized kernels and not claims
of equivalence to every published model in each family. All variants share token
embeddings, a tied output head, causal sequence semantics, and a common config map.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FAMILIES = (
    "transformer_mha",
    "transformer_gqa_mqa",
    "local_sliding_attention",
    "linear_kernel_attention",
    "state_space",
    "rwkv_like",
    "retention_retnet",
    "gated_rnn_gru",
    "hybrid_attention_recurrence",
    "memory_augmented",
)


def _norm(width: int) -> nn.Module:
    return nn.RMSNorm(width)


def _sinusoidal_positions(length: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / width)
    )
    angles = positions * frequencies.unsqueeze(0)
    encoding = torch.zeros((length, width), device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(angles)
    if width > 1:
        encoding[:, 1::2] = torch.cos(angles[:, : encoding[:, 1::2].shape[1]])
    return encoding.to(dtype=dtype).unsqueeze(0)


class SwiGLU(nn.Module):
    def __init__(self, width: int, inner: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, inner, bias=False)
        self.up = nn.Linear(width, inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class CausalAttention(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        kv_heads: int | None = None,
        window_size: int | None = None,
    ) -> None:
        super().__init__()
        kv_heads = kv_heads or heads
        if width % heads or heads % kv_heads:
            raise ValueError("hidden_size must divide by heads and kv_heads must divide heads")
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.window_size = window_size
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        q = self.q_proj(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_heads != self.heads:
            repeats = self.heads // self.kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        mask = None
        if self.window_size is not None:
            positions = torch.arange(length, device=x.device)
            distance = positions[:, None] - positions[None, :]
            mask = (distance >= 0) & (distance < self.window_size)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.o_proj(attended)


class LinearKernelAttention(nn.Module):
    """Causal positive-feature attention using prefix sums, O(T) in sequence length."""

    def __init__(self, width: int, heads: int, feature_dim: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("hidden_size must be divisible by n_heads")
        self.heads = heads
        self.head_dim = width // heads
        self.feature_dim = feature_dim
        self.q_proj = nn.Linear(width, heads * feature_dim, bias=False)
        self.k_proj = nn.Linear(width, heads * feature_dim, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        q = F.elu(self.q_proj(x).view(batch, length, self.heads, self.feature_dim)) + 1
        k = F.elu(self.k_proj(x).view(batch, length, self.heads, self.feature_dim)) + 1
        v = self.v_proj(x).view(batch, length, self.heads, self.head_dim)
        kv = torch.einsum("bthf,bthd->bthfd", k, v).cumsum(dim=1)
        k_sum = k.cumsum(dim=1)
        numerator = torch.einsum("bthf,bthfd->bthd", q, kv)
        denominator = torch.einsum("bthf,bthf->bth", q, k_sum).clamp_min(1e-6)
        result = numerator / denominator.unsqueeze(-1)
        return self.o_proj(result.reshape(batch, length, width))


class StateSpaceBlock(nn.Module):
    """Simple input-dependent diagonal state-space recurrence baseline."""

    def __init__(self, width: int, inner: int, state_size: int) -> None:
        super().__init__()
        self.inner = inner
        self.state_size = state_size
        self.in_proj = nn.Linear(width, inner * 2, bias=False)
        self.state_proj = nn.Linear(inner, state_size, bias=False)
        self.state_expand = nn.Linear(state_size, inner, bias=False)
        self.decay_logit = nn.Parameter(torch.zeros(state_size))
        self.out_proj = nn.Linear(inner, width, bias=False)
        self.norm = _norm(width)

    def forward(self, x: Tensor) -> Tensor:
        source = self.norm(x)
        drive, gate = self.in_proj(source).chunk(2, dim=-1)
        decay = torch.sigmoid(self.decay_logit).view(1, -1)
        state = drive.new_zeros((drive.shape[0], self.state_size))
        outputs = []
        for token in drive.unbind(dim=1):
            candidate = torch.tanh(self.state_proj(token))
            state = decay * state + (1 - decay) * candidate
            outputs.append(self.state_expand(state))
        recurrent = torch.stack(outputs, dim=1) if outputs else drive
        return x + self.out_proj(recurrent * torch.sigmoid(gate))


class RWKVLikeBlock(nn.Module):
    """Time-mix recurrent baseline with learned per-channel decay."""

    def __init__(self, width: int, inner: int) -> None:
        super().__init__()
        self.norm = _norm(width)
        self.key = nn.Linear(width, inner, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.receptance = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.decay_logit = nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor) -> Tensor:
        source = self.norm(x)
        keys = torch.tanh(self.key(source))
        values = self.value(source)
        receptance = torch.sigmoid(self.receptance(source))
        decay = torch.sigmoid(self.decay_logit).view(1, -1)
        state = torch.zeros_like(values[:, 0])
        outputs = []
        for key, value, gate in zip(keys.unbind(1), values.unbind(1), receptance.unbind(1)):
            state = decay * state + (1 - decay) * value * key.mean(dim=-1, keepdim=True)
            outputs.append(gate * state)
        mixed = torch.stack(outputs, dim=1) if outputs else values
        return x + self.output(mixed)


class RetentionBlock(nn.Module):
    """Causal multi-head retention with learned exponential relative decay."""

    def __init__(self, width: int, heads: int, inner: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("hidden_size must be divisible by n_heads")
        self.heads = heads
        self.head_dim = width // heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.decay_logit = nn.Parameter(torch.zeros(heads))
        self.norm = _norm(width)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        source = self.norm(x)
        q = self.q(source).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(source).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(source).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        positions = torch.arange(length, device=x.device)
        distance = positions[:, None] - positions[None, :]
        decay = torch.sigmoid(self.decay_logit).clamp_min(1e-4)
        relative = distance.clamp_min(0).to(dtype=x.dtype)
        bias = relative[None, None, :, :] * torch.log(decay)[None, :, None, None]
        causal = distance >= 0
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        scores = scores.masked_fill(~causal[None, None, :, :], torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores.float(), dim=-1).to(dtype=v.dtype)
        output = (weights @ v).transpose(1, 2).contiguous().view(batch, length, width)
        return x + self.out(output)


class GatedRecurrentBlock(nn.Module):
    def __init__(self, width: int, recurrent_size: int, cell_type: str) -> None:
        super().__init__()
        self.norm = _norm(width)
        if cell_type == "lstm":
            self.rnn: nn.Module = nn.LSTM(width, recurrent_size, batch_first=True)
        elif cell_type == "gru":
            self.rnn = nn.GRU(width, recurrent_size, batch_first=True)
        else:
            raise ValueError("cell_type must be gru or lstm")
        self.proj = nn.Linear(recurrent_size, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        recurrent, _ = self.rnn(self.norm(x))
        return x + self.proj(recurrent)


class MemoryAugmentedBlock(nn.Module):
    def __init__(self, width: int, heads: int, slots: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("hidden_size must be divisible by n_heads")
        self.norm = _norm(width)
        self.slots = nn.Parameter(torch.empty(slots, width))
        nn.init.normal_(self.slots, std=0.02)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.heads = heads
        self.head_dim = width // heads

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        source = self.norm(x)
        memory = self.slots.unsqueeze(0).expand(batch, -1, -1)
        q = self.query(source).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(memory).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(memory).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        read = F.scaled_dot_product_attention(q, k, v)
        read = read.transpose(1, 2).contiguous().view(batch, length, width)
        return x + self.output(read)


class HybridBlock(nn.Module):
    def __init__(self, width: int, heads: int, inner: int, state_size: int, use_attention: bool) -> None:
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            self.norm = _norm(width)
            self.core: nn.Module = CausalAttention(width, heads)
        else:
            self.core = StateSpaceBlock(width, inner, state_size)

    def forward(self, x: Tensor) -> Tensor:
        if self.use_attention:
            return x + self.core(self.norm(x))
        return self.core(x)


class ArchitectureCandidateLM(nn.Module):
    """Unified causal language-model wrapper for all ten candidate families."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = dict(config)
        family = str(config["family"])
        if family not in FAMILIES:
            raise ValueError(f"unsupported architecture family: {family}")
        width = int(config["hidden_size"])
        layers = int(config["n_layers"])
        vocab = int(config.get("vocab_size", 16_384))
        heads = int(config.get("n_heads", 1))
        inner = int(
            config.get(
                "channel_size",
                config.get("inner_size", config.get("ffn_hidden_size", width * 4)),
            )
        )
        ffn = int(config.get("ffn_hidden_size", width * 4))
        self.max_seq_len = int(config.get("max_seq_len", 2_048))
        self.embedding = nn.Embedding(vocab, width)
        blocks: list[nn.Module] = []
        for index in range(layers):
            if family == "transformer_mha":
                core = CausalAttention(width, heads)
                block = _AttentionFFNBlock(width, ffn, core)
            elif family == "transformer_gqa_mqa":
                core = CausalAttention(width, heads, int(config["kv_heads"]))
                block = _AttentionFFNBlock(width, ffn, core)
            elif family == "local_sliding_attention":
                core = CausalAttention(width, heads, window_size=int(config["window_size"]))
                block = _AttentionFFNBlock(width, ffn, core)
            elif family == "linear_kernel_attention":
                core = LinearKernelAttention(width, heads, int(config["feature_dim"]))
                block = _AttentionFFNBlock(width, ffn, core)
            elif family == "state_space":
                block = _StateFFNBlock(width, ffn, inner, int(config["state_size"]))
            elif family == "rwkv_like":
                block = _RWKVFFNBlock(width, ffn, inner)
            elif family == "retention_retnet":
                block = _RetentionFFNBlock(width, ffn, heads, inner)
            elif family == "gated_rnn_gru":
                block = _RecurrentFFNBlock(width, ffn, int(config["recurrent_size"]), str(config["cell_type"]))
            elif family == "hybrid_attention_recurrence":
                fraction = float(config["attention_fraction"])
                attention_layers = max(1, min(layers - 1, round(layers * fraction))) if layers > 1 else 1
                block = HybridBlock(width, heads, inner, int(config["state_size"]), index < attention_layers)
                if index < attention_layers:
                    block = _ResidualFFNWrapper(width, ffn, block)
                else:
                    block = _ResidualFFNWrapper(width, ffn, block, core_has_residual=True)
            else:
                block = _MemoryFFNBlock(width, ffn, heads, int(config["memory_slots"]))
            blocks.append(block)
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = _norm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids: Tensor, labels: Tensor | None = None) -> dict[str, Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")
        x = self.embedding(input_ids)
        x = x + _sinusoidal_positions(
            x.shape[1], x.shape[2], x.device, x.dtype
        )
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        result = {"logits": logits}
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            result["loss"] = F.cross_entropy(
                logits[:, :-1].contiguous().view(-1, logits.size(-1)),
                labels[:, 1:].contiguous().view(-1),
            )
        return result

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


class _AttentionFFNBlock(nn.Module):
    def __init__(self, width: int, ffn: int, core: nn.Module) -> None:
        super().__init__()
        self.norm1 = _norm(width)
        self.core = core
        self.norm2 = _norm(width)
        self.ffn = SwiGLU(width, ffn)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.core(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class _StateFFNBlock(nn.Module):
    def __init__(self, width: int, ffn: int, inner: int, state_size: int) -> None:
        super().__init__()
        self.core = StateSpaceBlock(width, inner, state_size)
        self.norm = _norm(width)
        self.ffn = SwiGLU(width, ffn)

    def forward(self, x: Tensor) -> Tensor:
        y = self.core(x)
        return y + self.ffn(self.norm(y))


class _RWKVFFNBlock(nn.Module):
    def __init__(self, width: int, ffn: int, inner: int) -> None:
        super().__init__()
        self.core = RWKVLikeBlock(width, inner)
        self.norm = _norm(width)
        self.ffn = SwiGLU(width, ffn)

    def forward(self, x: Tensor) -> Tensor:
        y = self.core(x)
        return y + self.ffn(self.norm(y))


class _RetentionFFNBlock(nn.Module):
    def __init__(self, width: int, ffn: int, heads: int, inner: int) -> None:
        super().__init__()
        self.core = RetentionBlock(width, heads, inner)
        self.norm = _norm(width)
        self.ffn = SwiGLU(width, ffn)

    def forward(self, x: Tensor) -> Tensor:
        y = self.core(x)
        return y + self.ffn(self.norm(y))


class _RecurrentFFNBlock(nn.Module):
    def __init__(self, width: int, ffn: int, recurrent: int, cell_type: str) -> None:
        super().__init__()
        self.core = GatedRecurrentBlock(width, recurrent, cell_type)
        self.norm = _norm(width)
        self.ffn = SwiGLU(width, ffn)

    def forward(self, x: Tensor) -> Tensor:
        y = self.core(x)
        return y + self.ffn(self.norm(y))


class _MemoryFFNBlock(nn.Module):
    def __init__(self, width: int, ffn: int, heads: int, slots: int) -> None:
        super().__init__()
        self.core = MemoryAugmentedBlock(width, heads, slots)
        self.norm = _norm(width)
        self.ffn = SwiGLU(width, ffn)

    def forward(self, x: Tensor) -> Tensor:
        y = self.core(x)
        return y + self.ffn(self.norm(y))


class _ResidualFFNWrapper(nn.Module):
    def __init__(self, width: int, ffn: int, core: nn.Module, core_has_residual: bool = False) -> None:
        super().__init__()
        self.core = core
        self.norm = _norm(width)
        self.ffn = SwiGLU(width, ffn)
        self.core_has_residual = core_has_residual

    def forward(self, x: Tensor) -> Tensor:
        y = self.core(x)
        if not self.core_has_residual:
            y = x + y
        return y + self.ffn(self.norm(y))


def build_architecture_model(config: dict[str, Any]) -> ArchitectureCandidateLM:
    """Factory used by training, audit and evaluation scripts."""
    return ArchitectureCandidateLM(config)
