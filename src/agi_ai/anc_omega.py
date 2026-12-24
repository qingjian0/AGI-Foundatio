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
ARCHITECTURE = "anc_omega_grouped_tanh_exact_multiscale_memory_v1"
FAST_MEMORY_DECAY = 0.90
SLOW_MEMORY_DECAY = 0.99
FAST_MEMORY_GAIN = 0.25
SLOW_MEMORY_GAIN = 0.10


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
    fast_memory: tuple[Tensor, ...] = ()
    slow_memory: tuple[Tensor, ...] = ()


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



class _ReferenceOrder(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w,h0):
  h,_=grouped_tanh_scan(x,w,h0)
  ctx.save_for_backward(h,w,h0)
  return h
 @staticmethod
 @torch.autograd.function.once_differentiable
 def backward(ctx,grad):
  h,w,h0=ctx.saved_tensors
  with torch.autocast(device_type="cpu", enabled=False):
   # Original einsum uses G,I,J times G,J,B.
   carry=torch.zeros_like(h0)
   dx=torch.empty_like(h)
   dw=None
   for t in range(h.shape[1]-1,-1,-1):
    # Use native tanh backward rather than reassociating (1-h*h)*g.
    total=grad[:,t]+carry
    d=torch.ops.aten.tanh_backward(total,h[:,t])
    dx[:,t]=d
    prev=h[:,t-1] if t else h0
    local=torch.bmm(d.permute(1,2,0),prev.transpose(0,1))
    dw=local if dw is None else dw+local
    carry=torch.bmm(w.transpose(1,2),d.permute(1,2,0)).permute(2,0,1)
   return dx,dw,carry

def reference_order_scan(x,w,h0):
 if x.ndim!=4 or h0.shape!=(x.shape[0],x.shape[2],x.shape[3]) or w.shape!=(x.shape[2],x.shape[3],x.shape[3]):raise ValueError('shape')
 if any(t.device.type!='cpu' for t in (x,w,h0)):raise ValueError('CPU only')
 if any(not t.is_floating_point()for t in (x,w,h0)):raise ValueError('float required')
 dtype=torch.float64 if h0.dtype==torch.float64 else torch.float32
 with torch.autocast(device_type="cpu", enabled=False):
  x,w,h0=x.to(dtype),w.to(dtype),h0.to(dtype)
  if not x.shape[1] or not x.shape[0]:return x,h0
  if min(x.shape[2:])<1:raise ValueError('empty group')
  h=_ReferenceOrder.apply(x,w,h0)
  return h,h[:,-1]


def multiscale_memory_scan(
    states: Tensor, fast0: Tensor, slow0: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Causal fast/slow exponential traces over recurrent states.

    The memory traces add no trainable parameters. Their carries are explicit
    so token streaming, chunking, and checkpoint recomputation share one
    deterministic state contract.
    """
    if states.ndim != 4 or states.shape[0] != fast0.shape[0] or (
        states.shape[2:] != fast0.shape[1:] or fast0.shape != slow0.shape
    ):
        raise ValueError("multi-timescale memory shape mismatch")
    if states.device != fast0.device or states.device != slow0.device:
        raise ValueError("multi-timescale memory tensors must share the device")
    dtype = _state_dtype(fast0.dtype)
    with torch.autocast(device_type=states.device.type, enabled=False):
        values = states.to(dtype)
        fast = fast0.to(dtype)
        slow = slow0.to(dtype)
        fast_outputs = []
        slow_outputs = []
        for token in values.unbind(dim=1):
            fast = FAST_MEMORY_DECAY * fast + (1.0 - FAST_MEMORY_DECAY) * token
            slow = SLOW_MEMORY_DECAY * slow + (1.0 - SLOW_MEMORY_DECAY) * token
            fast_outputs.append(fast)
            slow_outputs.append(slow)
        empty = values.new_empty(values.shape)
        fast_trace = torch.stack(fast_outputs, dim=1) if fast_outputs else empty
        slow_trace = torch.stack(slow_outputs, dim=1) if slow_outputs else empty
        return fast_trace, slow_trace, fast, slow


def parallel_multiscale_memory_scan(
    states: Tensor, fast0: Tensor, slow0: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Opt-in affine prefix scan: O(log(T)) depth, O(T log(T)) eager work.

    Uses only decaying powers, never their reciprocals. Reassociation changes
    roundoff; checkpoints should not switch strategies mid-run.
    """
    if states.shape[1] == 0:
        return multiscale_memory_scan(states, fast0, slow0)
    with torch.autocast(device_type=states.device.type, enabled=False):
        values = states.to(_state_dtype(fast0.dtype))

        def trace(carry: Tensor, decay: float) -> Tensor:
            out = values * (1.0 - decay)
            out = torch.cat((out[:, :1] + decay * carry.to(values.dtype).unsqueeze(1), out[:, 1:]), dim=1)
            stride = 1
            while stride < out.shape[1]:
                out = torch.cat((out[:, :stride], out[:, stride:] + (decay ** stride) * out[:, :-stride]), dim=1)
                stride *= 2
            return out

        fast = trace(fast0, FAST_MEMORY_DECAY)
        slow = trace(slow0, SLOW_MEMORY_DECAY)
        return fast, slow, fast[:, -1].clone(), slow[:, -1].clone()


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
    def __init__(self, config: ANCOmegaConfig, *, parallel_memory_scan: bool = False) -> None:
        super().__init__()
        self.config = config
        self.parallel_memory_scan = parallel_memory_scan
        self.tree_adjoint = False
        self.reference_order_adjoint = False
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

    def scan_chunk(
        self, hidden: Tensor, state: Tensor, fast_memory: Tensor, slow_memory: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, t, d = hidden.shape
        x = self.input_projection(self.recurrent_norm(hidden)).reshape(
            b, t, self.config.groups, self.config.group_dim,
        )
        w = bounded_recurrent_weight(self.recurrent_weight, self.config.contraction_bound)
        if self.reference_order_adjoint:
            h, state = reference_order_scan(x, w, state)
        elif self.tree_adjoint:
            h, state = tree_adjoint_scan(x, w, state, newton=self.newton)
        else:
            h, state = grouped_tanh_scan(x, w, state)
        scan = parallel_multiscale_memory_scan if self.parallel_memory_scan else multiscale_memory_scan
        fast_trace, slow_trace, fast_memory, slow_memory = scan(
            h, fast_memory, slow_memory,
        )
        memory_augmented = (
            h + FAST_MEMORY_GAIN * fast_trace + SLOW_MEMORY_GAIN * slow_trace
        )
        hidden = hidden + self.output_projection(
            memory_augmented.reshape(b, t, d).to(hidden.dtype),
        )
        hidden = hidden + self.ffn_down(F.silu(self.ffn_up(self.ffn_norm(hidden))))
        return hidden, state, fast_memory, slow_memory


class ANCOmegaModel(nn.Module):
    """Tied-byte embedding, grouped recurrent blocks, exact torch backend."""

    def __init__(
        self, candidate: dict[str, Any], *, activation_checkpoint_chunk_size: int | None = 64,
        parallel_memory_scan: bool = False,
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
            _ANCOmegaBlock(self.config, parallel_memory_scan=parallel_memory_scan) for _ in range(self.config.layer_count)
        )
        self.output_norm = _RMSNorm(d, affine_bias=True)
        if self.count_parameters() != anc_omega_parameter_count(self.config):
            raise RuntimeError("ANC-Omega instantiated parameters disagree with the formula")

    def use_tree_adjoint(self, enabled=True, *, newton=False):
        """Select the experimental first-order VJP before forward."""
        for block in self.blocks:
            block.tree_adjoint = enabled
            if enabled:
                block.reference_order_adjoint = False
            block.newton = enabled and newton
        return self

    def use_reference_order_adjoint(self, enabled=True):
        """Opt-in CPU first-order adjoint with reference FP accumulation ordering."""
        if enabled and self.embedding.weight.device.type != "cpu":
            raise ValueError("reference-order adjoint is CPU only")
        for block in self.blocks:
            block.reference_order_adjoint = enabled
            if enabled:
                block.tree_adjoint = False
                block.newton = False
        return self

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def initial_state(self, batch_size: int) -> ANCOmegaState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        p = self.embedding.weight
        recurrent = tuple(
            block.initial_state(batch_size, p.device, p.dtype) for block in self.blocks
        )
        return ANCOmegaState(
            recurrent,
            tuple(torch.zeros_like(value) for value in recurrent),
            tuple(torch.zeros_like(value) for value in recurrent),
        )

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
        for memory_stream in (state.fast_memory, state.slow_memory):
            if memory_stream and len(memory_stream) != len(self.blocks):
                raise ValueError("ANC-Omega memory state layer count mismatch")
            for memory in memory_stream:
                if (
                    memory.shape != expected or memory.device != p.device
                    or memory.dtype != _state_dtype(p.dtype)
                ):
                    raise ValueError("ANC-Omega memory state shape, device, or dtype mismatch")

    def parameter_manifest(self) -> dict[str, Any]:
        c = self.config
        recurrent_elements = c.layer_count * c.hidden_width
        elements = 3 * recurrent_elements
        chunk = self.activation_checkpoint_chunk_size
        return {
            "architecture": ARCHITECTURE,
            "target_parameters": c.target_parameters,
            "trainable_parameters": self.count_parameters(),
            "parameter_error_pct": 100 * abs(self.count_parameters() - c.target_parameters)
            / c.target_parameters,
            "solution": {
                **asdict(c), "groups": c.groups, "recurrent_update": "grouped_tanh_exact",
                "backend": ("reference_order_cpu_vjp" if self.blocks[0].reference_order_adjoint else "newton_tree_vjp" if self.blocks[0].newton else "serial_tree_vjp" if self.blocks[0].tree_adjoint else "torch_serial"), "vocabulary_size": VOCAB_SIZE,
                "position": "recurrent_order", "tied_input_output_embeddings": True,
            },
            "runtime_state_elements_per_sequence": elements,
            "runtime_state_bytes_per_sequence_float32": elements * 4,
            "runtime_state_breakdown": {
                "recurrent_elements": recurrent_elements,
                "fast_memory_elements": recurrent_elements,
                "slow_memory_elements": recurrent_elements,
                "total_elements": elements,
            },
            "multi_timescale_memory": {
                "enabled": True,
                "decays": [FAST_MEMORY_DECAY, SLOW_MEMORY_DECAY],
                "scan_strategy": "affine_prefix" if self.blocks[0].parallel_memory_scan else "serial",
                "gains": [FAST_MEMORY_GAIN, SLOW_MEMORY_GAIN],
                "trainable_parameters": 0,
                "update": "causal_exponential_trace_of_recurrent_state",
                "status": "experimental_fixed_timescale_baseline",
            },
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
        self,
        input_ids: Tensor,
        state: ANCOmegaState | None = None,
        *,
        return_state: bool = False,
        return_features: bool = False,
    ) -> (
        Tensor
        | tuple[Tensor, ANCOmegaState]
        | tuple[Tensor, Tensor]
        | tuple[Tensor, ANCOmegaState, Tensor]
    ):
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
        next_fast_memory = []
        next_slow_memory = []
        fast_previous = previous.fast_memory or tuple(torch.zeros_like(v) for v in previous.layers)
        slow_previous = previous.slow_memory or tuple(torch.zeros_like(v) for v in previous.layers)
        chunk_size = self.activation_checkpoint_chunk_size or max(t, 1)
        use_checkpoint = (
            self.training and torch.is_grad_enabled()
            and self.activation_checkpoint_chunk_size is not None
        )
        for block, prior, fast_memory, slow_memory in zip(
            self.blocks, previous.layers, fast_previous, slow_previous, strict=True,
        ):
            outputs = []
            for start in range(0, t, chunk_size):
                chunk = hidden[:, start:start + chunk_size]
                if use_checkpoint:
                    y, prior, fast_memory, slow_memory = checkpoint(
                        block.scan_chunk, chunk, prior, fast_memory, slow_memory,
                        use_reentrant=False,
                    )
                else:
                    y, prior, fast_memory, slow_memory = block.scan_chunk(
                        chunk, prior, fast_memory, slow_memory,
                    )
                outputs.append(y)
            if outputs:
                hidden = torch.cat(outputs, dim=1)
            next_states.append(prior)
            next_fast_memory.append(fast_memory)
            next_slow_memory.append(slow_memory)
        logits = self.output_norm(hidden) @ self.embedding.weight.t()
        next_state = ANCOmegaState(
            tuple(next_states), tuple(next_fast_memory), tuple(next_slow_memory),
        )
        if return_state and return_features:
            return logits, next_state, hidden
        if return_state:
            return logits, next_state
        if return_features:
            return logits, hidden
        return logits
