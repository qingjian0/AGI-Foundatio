"""ANC-Omega causal byte LM using the exact grouped nonlinear recurrence.

The torch reference computes h[t] = tanh(x[t] + W h[t-1]) directly, with
shared per-layer grouped matrices and explicit recurrent state. It does not
claim the approximate Newton solver, certified adjoint or GPU scan as an
implemented training backend.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

VOCAB_SIZE = 256
EPSILON = 1e-6
ARCHITECTURE = "anc_omega_grouped_tanh_exact_v1"


@dataclass(frozen=True)
class ANCOmegaConfig:
    hidden_width: int
    group_dim: int
    feed_forward_width: int
    layer_count: int
    context_length: int
    contraction_bound: float
    target_parameters: int
    parameter_tolerance_pct: float

    @property
    def groups(self) -> int:
        return self.hidden_width // self.group_dim


@dataclass(frozen=True)
class ANCOmegaState:
    layers: tuple[Tensor, ...]


def anc_omega_parameter_count(config: ANCOmegaConfig) -> int:
    d, f = config.hidden_width, config.feed_forward_width
    # Tied byte embedding + affine output RMS norm; each block has two
    # projections, two RMS scale vectors, one grouped W and a two-layer FFN.
    per_layer = 2 * d * d + config.groups * config.group_dim**2 + 2 * d * f + f + 5 * d
    return VOCAB_SIZE * d + 2 * d + config.layer_count * per_layer


def load_anc_omega_config(candidate: dict[str, Any]) -> ANCOmegaConfig:
    if candidate.get("family") != "anc_omega":
        raise ValueError("ANC-Omega candidate family must be anc_omega")
    factors = candidate["factors"]
    if factors.get("recurrent_update") != "grouped_tanh_exact":
        raise ValueError("ANC-Omega currently implements only grouped_tanh_exact")
    if factors.get("position") != "recurrent_order":
        raise ValueError("ANC-Omega currently implements only recurrent_order")
    config = ANCOmegaConfig(
        hidden_width=int(factors["hidden_width"]),
        group_dim=int(factors["group_dim"]),
        feed_forward_width=int(factors["feed_forward_width"]),
        layer_count=int(factors["depth"]),
        context_length=int(factors["context"]),
        contraction_bound=float(factors["contraction_bound"]),
        target_parameters=int(candidate["parameter_target"]),
        parameter_tolerance_pct=float(candidate["parameter_tolerance_pct"]),
    )
    if min(
        config.hidden_width, config.group_dim, config.feed_forward_width,
        config.layer_count, config.context_length, config.target_parameters,
    ) < 1:
        raise ValueError("ANC-Omega dimensions and target must be positive")
    if config.hidden_width % config.group_dim:
        raise ValueError("hidden_width must be divisible by group_dim")
    if not math.isfinite(config.contraction_bound) or not 0 < config.contraction_bound < 1:
        raise ValueError("contraction_bound must lie in (0, 1)")
    if not math.isfinite(config.parameter_tolerance_pct) or config.parameter_tolerance_pct < 0:
        raise ValueError("parameter_tolerance_pct must be finite and nonnegative")
    actual = anc_omega_parameter_count(config)
    if abs(actual - config.target_parameters) * 100 > (
        config.target_parameters * config.parameter_tolerance_pct
    ):
        raise ValueError("ANC-Omega dimensions are outside the parameter tolerance")
    return config


def _state_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def bounded_recurrent_weight(raw_weight: Tensor, rho: float) -> Tensor:
    """Cap each absolute row sum at rho, up to floating point roundoff."""
    acc_dtype = _state_dtype(raw_weight.dtype)
    w = raw_weight.to(acc_dtype)
    divisor = (w.abs().sum(dim=-1, keepdim=True) / rho).clamp_min(1)
    return w / divisor


def grouped_tanh_scan(x: Tensor, w: Tensor, h0: Tensor) -> tuple[Tensor, Tensor]:
    """Exact sequential reference: x [B,T,G,D], w [G,D,D], h0 [B,G,D]."""
    if x.ndim != 4 or x.shape[2:] != h0.shape[1:] or x.shape[0] != h0.shape[0]:
        raise ValueError("grouped nonlinear scan input/state shape mismatch")
    if w.shape != (x.shape[2], x.shape[3], x.shape[3]):
        raise ValueError("grouped nonlinear scan weight shape mismatch")
    if x.device != w.device or x.device != h0.device:
        raise ValueError("grouped nonlinear scan tensors must share the device")
    # Disable autocast inside the recurrent map; keep the state in FP32/FP64.
    # This is a precision contract, not a roundoff-enclosed certificate.
    dtype = _state_dtype(h0.dtype)
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.to(dtype)
        w = w.to(dtype)
        state = h0.to(dtype)
        outputs = []
        for token in x.unbind(dim=1):
            state = torch.tanh(token + torch.einsum("gij,bgj->bgi", w, state))
            outputs.append(state)
        return (torch.stack(outputs, dim=1) if outputs else x), state


def _prefix(a, b):
    """Inclusive affine scan on time axis zero with zero initial carry."""
    if len(b) == 1:
        return b
    n = len(b) // 2
    right = a[1::2]
    paired = _prefix(right @ a[:2*n:2], b[1::2] + right @ b[:2*n:2])
    even = torch.cat((b[:1], b[2::2] + a[2::2] @ paired[:(len(b)-1)//2]))
    zipped = torch.stack((even[:n], paired), dim=1).flatten(0, 1)
    return torch.cat((zipped, even[n:]))


@torch.no_grad()
def newton_states(x, w, h0, budget=5):
    """Bound state error by residual/(1-rho) in real arithmetic only.

    Per-chunk first-order training approximation. Dense Jacobians require
    bounded chunks. Each acceptance check synchronizes accelerator execution.
    """
    if not x.size(1) or budget <= 0:
        return grouped_tanh_scan(x, w, h0)[0], False
    with torch.autocast(device_type=x.device.type, enabled=False):
        dtype = _state_dtype(h0.dtype)
        x, w = x.to(dtype), w.to(dtype)
        rho = w.abs().sum(-1).amax()
        tolerance = 1e-11 if dtype == torch.float64 else 1e-5
        h = torch.tanh(x)
        for iteration in range(budget + 1):
            prev = torch.cat((h0[:, None], h[:, :-1]), 1)
            f = torch.tanh(x + torch.einsum("gij,btgj->btgi", w, prev))
            residual = f - h
            if bool((rho < 1) & (residual.abs().amax() <= tolerance * (1 - rho))):
                return h, True
            if iteration < budget:
                jac = (1 - f.square()).unsqueeze(-1) * w
                delta = _prefix(jac.transpose(0, 1), residual.transpose(0, 1).unsqueeze(-1))
                h = (h + delta.squeeze(-1).transpose(0, 1)).clamp(-1, 1)
        return grouped_tanh_scan(x, w, h0)[0], False


class _TreeAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, h0, newton):
        h, _ = newton_states(x, w, h0) if newton else grouped_tanh_scan(x, w, h0)
        ctx.save_for_backward(h, w, h0)
        return h

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        h, w, h0 = ctx.saved_tensors
        with torch.autocast(device_type=h.device.type, enabled=False):
            # dx[t] = D[t] (grad[t] + W.T dx[t+1]); shared W across B,T.
            d = (1 - h.square()).transpose(0, 1).flip(0).unsqueeze(-1)
            wt = w.to(h.dtype).transpose(-1, -2)
            b = d * grad.transpose(0, 1).flip(0).unsqueeze(-1)
            dx = _prefix(d * wt, b).squeeze(-1).flip(0).transpose(0, 1)
            prev = torch.cat((h0[:, None], h[:, :-1]), dim=1)
            dw = torch.einsum("btgi,btgj->gij", dx, prev)
            dh0 = torch.einsum("gij,bgj->bgi", wt, dx[:, 0])
            return dx, dw, dh0, None


def tree_adjoint_scan(x, w, h0, *, newton=False):
    """Serial or bounded Newton forward, first-order tree VJP. Use bounded chunks for storage."""
    if x.size(1) == 0:
        return grouped_tanh_scan(x, w, h0)
    h = _TreeAdjoint.apply(x, w, h0, newton)
    return h, h[:, -1]


class _RMSNorm(nn.Module):
    def __init__(self, width: int, *, affine_bias: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width)) if affine_bias else None

    def forward(self, x: Tensor) -> Tensor:
        z = x.to(_state_dtype(x.dtype))
        z = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + EPSILON)
        y = z.to(x.dtype) * self.weight
        return y if self.bias is None else y + self.bias


class _ANCOmegaBlock(nn.Module):
    def __init__(self, config: ANCOmegaConfig) -> None:
        super().__init__()
        self.config = config
        self.tree_adjoint = False
        self.newton = False
        d, f, p = config.hidden_width, config.feed_forward_width, config.group_dim
        self.recurrent_norm = _RMSNorm(d)
        self.input_projection = nn.Linear(d, d)
        self.recurrent_weight = nn.Parameter(torch.empty(config.groups, p, p))
        nn.init.normal_(self.recurrent_weight, std=0.5 / math.sqrt(p))
        self.output_projection = nn.Linear(d, d)
        self.ffn_norm = _RMSNorm(d)
        self.ffn_up = nn.Linear(d, f)
        self.ffn_down = nn.Linear(f, d)

    def initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return torch.zeros(
            batch_size, self.config.groups, self.config.group_dim,
            device=device, dtype=_state_dtype(dtype),
        )

    def scan_chunk(self, hidden: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        b, t, d = hidden.shape
        x = self.input_projection(self.recurrent_norm(hidden)).reshape(
            b, t, self.config.groups, self.config.group_dim,
        )
        w = bounded_recurrent_weight(self.recurrent_weight, self.config.contraction_bound)
        if self.tree_adjoint:
            h, state = tree_adjoint_scan(x, w, state, newton=self.newton)
        else:
            h, state = grouped_tanh_scan(x, w, state)
        hidden = hidden + self.output_projection(h.reshape(b, t, d).to(hidden.dtype))
        hidden = hidden + self.ffn_down(F.silu(self.ffn_up(self.ffn_norm(hidden))))
        return hidden, state


class ANCOmegaModel(nn.Module):
    """Tied-byte embedding, grouped recurrent blocks, exact torch backend."""

    def __init__(
        self, candidate: dict[str, Any], *, activation_checkpoint_chunk_size: int | None = 64,
    ) -> None:
        super().__init__()
        if activation_checkpoint_chunk_size is not None and activation_checkpoint_chunk_size < 1:
            raise ValueError("activation_checkpoint_chunk_size must be positive or None")
        self.activation_checkpoint_chunk_size = activation_checkpoint_chunk_size
        self.config = load_anc_omega_config(candidate)
        d = self.config.hidden_width
        self.embedding = nn.Embedding(VOCAB_SIZE, d)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            _ANCOmegaBlock(self.config) for _ in range(self.config.layer_count)
        )
        self.output_norm = _RMSNorm(d, affine_bias=True)
        if self.count_parameters() != anc_omega_parameter_count(self.config):
            raise RuntimeError("ANC-Omega instantiated parameters disagree with the formula")

    def use_tree_adjoint(self, enabled=True, *, newton=False):
        """Select the experimental first-order VJP before forward."""
        for block in self.blocks:
            block.tree_adjoint = enabled
            block.newton = enabled and newton
        return self

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def initial_state(self, batch_size: int) -> ANCOmegaState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        p = self.embedding.weight
        return ANCOmegaState(tuple(
            block.initial_state(batch_size, p.device, p.dtype) for block in self.blocks
        ))

    def _validate_state(self, state: ANCOmegaState, batch_size: int) -> None:
        if not isinstance(state, ANCOmegaState) or len(state.layers) != len(self.blocks):
            raise ValueError("ANC-Omega state type or layer count mismatch")
        p = self.embedding.weight
        expected = (batch_size, self.config.groups, self.config.group_dim)
        for layer in state.layers:
            if (
                layer.shape != expected or layer.device != p.device
                or layer.dtype != _state_dtype(p.dtype)
            ):
                raise ValueError("ANC-Omega state shape, device, or dtype mismatch")

    def parameter_manifest(self) -> dict[str, Any]:
        c = self.config
        elements = c.layer_count * c.hidden_width
        chunk = self.activation_checkpoint_chunk_size
        return {
            "architecture": ARCHITECTURE,
            "target_parameters": c.target_parameters,
            "trainable_parameters": self.count_parameters(),
            "parameter_error_pct": 100 * abs(self.count_parameters() - c.target_parameters)
            / c.target_parameters,
            "solution": {
                **asdict(c), "groups": c.groups, "recurrent_update": "grouped_tanh_exact",
                "backend": ("newton_tree_vjp" if self.blocks[0].newton else "serial_tree_vjp" if self.blocks[0].tree_adjoint else "torch_serial"), "vocabulary_size": VOCAB_SIZE,
                "position": "recurrent_order", "tied_input_output_embeddings": True,
            },
            "runtime_state_elements_per_sequence": elements,
            "runtime_state_bytes_per_sequence_float32": elements * 4,
            "activation_checkpoint": {
                "enabled_by_default": chunk is not None,
                "chunk_size_tokens": chunk,
                "context_chunks": math.ceil(c.context_length / chunk) if chunk else 1,
                "note": "Chunk checkpoints preserve full gradients across state boundaries.",
            },
            "causal": True,
            "certified_parallel_backend_enabled": False,
            "parameters": [
                {"name": name, "shape": list(p.shape), "numel": p.numel()}
                for name, p in self.named_parameters()
            ],
        }

    def forward(
        self, input_ids: Tensor, state: ANCOmegaState | None = None, *, return_state: bool = False,
    ) -> Tensor | tuple[Tensor, ANCOmegaState]:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be torch.long with shape [batch, sequence]")
        if input_ids.numel() and (
            bool((input_ids < 0).any()) or bool((input_ids >= VOCAB_SIZE).any())
        ):
            raise ValueError("byte IDs must be in [0, 255]")
        b, t = input_ids.shape
        previous = self.initial_state(b) if state is None else state
        self._validate_state(previous, b)
        hidden = self.embedding(input_ids)
        next_states = []
        chunk_size = self.activation_checkpoint_chunk_size or max(t, 1)
        use_checkpoint = (
            self.training and torch.is_grad_enabled()
            and self.activation_checkpoint_chunk_size is not None
        )
        for block, prior in zip(self.blocks, previous.layers, strict=True):
            outputs = []
            for start in range(0, t, chunk_size):
                chunk = hidden[:, start:start + chunk_size]
                if use_checkpoint:
                    y, prior = checkpoint(block.scan_chunk, chunk, prior, use_reentrant=False)
                else:
                    y, prior = block.scan_chunk(chunk, prior)
                outputs.append(y)
            if outputs:
                hidden = torch.cat(outputs, dim=1)
            next_states.append(prior)
        logits = self.output_norm(hidden) @ self.embedding.weight.t()
        return (logits, ANCOmegaState(tuple(next_states))) if return_state else logits
