"""Randomly initialized decoder-only Transformer for AGI-100M research."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F


@dataclass(frozen=True)
class LMConfig:
    vocab_size: int = 16_384
    max_seq_len: int = 2_048
    n_layers: int = 12
    hidden_size: int = 768
    n_heads: int = 12
    ffn_hidden_size: int = 2_048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    linear_bias: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.hidden_size % self.n_heads:
            raise ValueError("hidden_size must be divisible by n_heads")
        if self.hidden_size // self.n_heads % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if min(self.vocab_size, self.max_seq_len, self.n_layers,
               self.hidden_size, self.n_heads, self.ffn_hidden_size) <= 0:
            raise ValueError("model dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


def expected_parameter_count(config: LMConfig) -> int:
    """Count parameters for the exact module layout implemented below."""
    h = config.hidden_size
    v = config.vocab_size
    layers = config.n_layers
    f = config.ffn_hidden_size
    bias = config.linear_bias
    embedding = v * h
    attention = 4 * h * h + (4 * h if bias else 0)
    swiglu = 3 * h * f + (2 * f + h if bias else 0)
    norms_per_layer = 2 * h
    final_norm = h
    lm_head = 0 if config.tie_embeddings else v * h
    return embedding + layers * (attention + swiglu + norms_per_layer) + final_norm + lm_head


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.eps).to(dtype=x.dtype)
        return normalized * self.weight.to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.attention_window = 0
        self.attention_reset = 0
        self.n_heads = config.n_heads
        self.head_dim = config.hidden_size // config.n_heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(
            config.hidden_size, 3 * config.hidden_size, bias=config.linear_bias
        )
        self.proj = nn.Linear(
            config.hidden_size, config.hidden_size, bias=config.linear_bias
        )
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[-2]
        positions = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        frequencies = torch.outer(positions, self.inv_freq)
        angles = torch.cat((frequencies, frequencies), dim=-1)
        cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
        sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
        return x * cos + _rotate_half(x) * sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, width = x.shape
        qkv = self.qkv(x).view(
            batch, seq_len, 3, self.n_heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)
        q = self._apply_rope(q.transpose(1, 2))
        k = self._apply_rope(k.transpose(1, 2))
        v = v.transpose(1, 2)
        mask = None
        if self.attention_window and seq_len > self.attention_window:
            ids = torch.arange(seq_len, device=x.device)
            distance = ids[:, None] - ids[None, :]
            mask = (distance >= 0) & (distance < self.attention_window)
        if self.attention_reset and seq_len > self.attention_reset:
            ids = torch.arange(seq_len, device=x.device)
            block = ids // self.attention_reset
            within = (block[:, None] == block[None, :]) & (ids[:, None] >= ids[None, :])
            mask = within if mask is None else mask & within
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            attn_mask=mask,
            is_causal=mask is None,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, width)
        return self.proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(
            config.hidden_size, config.ffn_hidden_size, bias=config.linear_bias
        )
        self.up = nn.Linear(
            config.hidden_size, config.ffn_hidden_size, bias=config.linear_bias
        )
        self.down = nn.Linear(
            config.ffn_hidden_size, config.hidden_size, bias=config.linear_bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = SwiGLU(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class AGI100MLM(nn.Module):
    """A from-scratch causal LM; no pretrained checkpoint is loaded."""

    def __init__(self, config: LMConfig | None = None, *, rematerialize_blocks: bool = False, attention_window: int = 0, attention_reset: int = 0) -> None:
        super().__init__()
        self.config = config or LMConfig()
        self.rematerialize_blocks = rematerialize_blocks
        self.token_embedding = nn.Embedding(
            self.config.vocab_size, self.config.hidden_size
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(self.config) for _ in range(self.config.n_layers)]
        )
        if not 0 <= attention_window <= self.config.max_seq_len:
            raise ValueError('attention window outside model context')
        for block in self.blocks:
            block.attn.attention_window = attention_window
            block.attn.attention_reset = attention_reset
        self.final_norm = RMSNorm(
            self.config.hidden_size, self.config.rms_norm_eps
        )
        self.lm_head = nn.Linear(
            self.config.hidden_size,
            self.config.vocab_size,
            bias=False,
        )
        if self.config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            if self.rematerialize_blocks and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        logits = self.lm_head(self.final_norm(x))
        result = {"logits": logits}
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            result["loss"] = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                labels[:, 1:].contiguous().view(-1),
            )
        return result

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
