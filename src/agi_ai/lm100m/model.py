"""Randomly initialized decoder-only Transformer for AGI-100M research."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .anc_mixer import ANCMixer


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
    architecture: str = "transformer"
    anc_chunk_size: int = 0

    def __post_init__(self) -> None:
        if self.anc_chunk_size < 0:
            raise ValueError("anc_chunk_size must be nonnegative")
        if self.architecture not in ("transformer", "anc"):
            raise ValueError("unknown architecture")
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
    projections = 7 if config.architecture == "anc" else 4
    attention = projections * h * h + (projections * h if bias else 0)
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
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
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
        self.attn = (ANCMixer(config) if config.architecture == "anc"
                     else CausalSelfAttention(config))
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = SwiGLU(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class AGI100MLM(nn.Module):
    """A from-scratch causal LM; no pretrained checkpoint is loaded."""

    def __init__(self, config: LMConfig | None = None) -> None:
        super().__init__()
        self.config = config or LMConfig()
        self.token_embedding = nn.Embedding(
            self.config.vocab_size, self.config.hidden_size
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(self.config) for _ in range(self.config.n_layers)]
        )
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

    @torch.no_grad()
    def stream(self, input_ids, states=None, *, last_logits_only=False):
        """ANC inference with one fixed-size recurrent state per layer."""
        if self.config.architecture != "anc":
            raise ValueError("stream requires ANC architecture")
        if self.training:
            raise ValueError("stream requires eval mode")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("expected nonempty [batch, sequence] input")
        if states is None:
            states = [None] * len(self.blocks)
        if len(states) != len(self.blocks):
            raise ValueError("one state required per block")
        x = self.token_embedding(input_ids)
        next_states = []
        for block, state in zip(self.blocks, states):
            y, state = block.attn.stream(block.attn_norm(x), state,
                                         chunk_size=self.config.anc_chunk_size if x.shape[1] > 1 else 0)
            x = x + y
            x = x + block.ffn(block.ffn_norm(x))
            next_states.append(state)
        if last_logits_only:
            x = x[:, -1:, :]
        return {"logits": self.lm_head(self.final_norm(x)), "states": tuple(next_states)}

    @torch.no_grad()
    def generate_stream(self, input_ids, max_new_tokens, *, prefill_chunk_size=256):
        """Greedy generation with bounded prefill workspace and recurrent state."""
        if self.training or self.config.architecture != "anc":
            raise ValueError("generate_stream requires ANC in eval mode")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("expected nonempty [batch, sequence] input")
        if prefill_chunk_size < 1 or max_new_tokens < 0:
            raise ValueError("invalid generation length or chunk size")
        if max_new_tokens == 0:
            return input_ids[:, :0]
        states = None
        for part in input_ids.split(prefill_chunk_size, dim=1):
            result = self.stream(part, states, last_logits_only=True)
            states = result["states"]
        generated = []
        for step in range(max_new_tokens):
            token = result["logits"].argmax(dim=-1)
            generated.append(token)
            if step + 1 < max_new_tokens:
                result = self.stream(token, states, last_logits_only=True)
                states = result["states"]
        return torch.cat(generated, dim=1)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
