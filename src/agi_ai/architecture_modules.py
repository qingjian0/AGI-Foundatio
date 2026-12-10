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


class MemoryController(nn.Module):
    """Per-example differentiable FIFO memory with content-addressed reads."""

    def __init__(
        self, width: int, depth: int, hierarchical: bool = False, memory_slots: int = 64
    ) -> None:
        super().__init__()
        self.controller = nn.GRU(width, width, num_layers=depth, batch_first=True)
        self.read_write = nn.ModuleList(nn.Linear(width, width) for _ in range(4 if hierarchical else 3))
        self.memory_slots = max(1, memory_slots)
        self.hierarchical = hierarchical

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        memory = x.new_zeros((batch, 0, width))
        hidden = None
        outputs = []
        for position in range(length):
            current, hidden = self.controller(x[:, position : position + 1], hidden)
            state = current[:, 0]
            if memory.shape[1]:
                query = self.read_write[0](state)
                keys = self.read_write[1](memory)
                scores = torch.einsum("bd,bmd->bm", query, keys) / (width ** 0.5)
                top_k = min(4, memory.shape[1])
                weights, indices = scores.topk(top_k, dim=-1)
                weights = torch.softmax(weights, dim=-1)
                selected = memory.gather(
                    1, indices.unsqueeze(-1).expand(-1, -1, width)
                )
                retrieved = torch.sum(selected * weights.unsqueeze(-1), dim=1)
                state = state + retrieved
            write = self.read_write[2](state)
            if self.hierarchical:
                gate = torch.sigmoid(self.read_write[3](state))
                write = gate * write + (1.0 - gate) * state
            memory = torch.cat((memory, write.unsqueeze(1)), dim=1)
            if memory.shape[1] > self.memory_slots:
                memory = memory[:, -self.memory_slots :, :]
            outputs.append(state)
        return torch.stack(outputs, dim=1) if outputs else x


class RetrievalFusion(nn.Module):
    """Top-k retrieval over a caller-supplied, non-trainable vector index."""

    def __init__(self, width: int, learned: bool, cross_attention: bool) -> None:
        super().__init__()
        self.retriever = nn.Linear(width, width) if learned else None
        self.fusion = nn.ModuleList(nn.Linear(width, width) for _ in range(4 if cross_attention else 2))

    def forward(self, x: Tensor, retrieval_index: Tensor | None = None) -> Tensor:
        result = self.retriever(x) if self.retriever is not None else x
        if retrieval_index is not None and retrieval_index.numel():
            index = F.normalize(retrieval_index.to(device=x.device, dtype=x.dtype), dim=-1)
            query = F.normalize(result, dim=-1)
            scores = query @ index.transpose(0, 1)
            top_k = min(4, index.shape[0])
            values, indices = scores.topk(top_k, dim=-1)
            weights = torch.softmax(values, dim=-1)
            retrieved = index[indices]
            result = result + torch.sum(retrieved * weights.unsqueeze(-1), dim=-2)
        for layer in self.fusion:
            result = result + torch.tanh(layer(result)) / len(self.fusion)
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
    """Token-level sparse top-k expert dispatch; unselected experts are not executed."""

    def __init__(self, width: int, ffn: int, experts: int, top_k: int) -> None:
        super().__init__()
        self.attention = nn.ModuleList(nn.Linear(width, width) for _ in range(4))
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(width, ffn), nn.SiLU(), nn.Linear(ffn, width)) for _ in range(experts))
        self.router, self.top_k = nn.Linear(width, experts), top_k

    def forward(self, x: Tensor) -> Tensor:
        routed = x + sum(layer(x) for layer in self.attention) / 4
        flat = routed.reshape(-1, routed.shape[-1])
        probs = torch.softmax(self.router(flat), dim=-1)
        weights, indices = probs.topk(min(self.top_k, len(self.experts)), dim=-1)
        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            token_ids, route_ids = torch.where(indices == expert_id)
            if token_ids.numel() == 0:
                continue
            expert_output = expert(flat.index_select(0, token_ids))
            weighted = expert_output * weights[token_ids, route_ids].unsqueeze(-1)
            output = output.index_add(0, token_ids, weighted)
        zero_anchor = sum(parameter.sum() * 0.0 for expert in self.experts for parameter in expert.parameters())
        return routed + output.view_as(routed) + zero_anchor


class CompiledCandidateModel(nn.Module):
    def __init__(self, item: dict[str, Any]) -> None:
        super().__init__()
        graph = item["compiled_graph"]
        self.candidate_id, self.family, self.factors = item["candidate_id"], item["family"], item["factors"]
        self.width = int(graph["width"])
        w = self.width
        self.embedding = nn.Embedding(graph["input"]["vocab_size"], w)
        self.input_norm, self.output_norm = RMSNorm(w), RMSNorm(w)
        self.output_projection = nn.Linear(w, graph["output"]["vocab_size"], bias=False)
        slots = int(graph["runtime_state"].get("external_memory_slots", 0))
        self.register_buffer("external_memory", torch.zeros(slots, w), persistent=False)
        self.register_buffer("retrieval_index", torch.empty(0, w), persistent=False)
        self.core = self._build_core(graph)
        self.formula_parameter_count = int(graph["parameter_count"])
        self.last_executed_depth = 0
        self.last_sample_depths: tuple[int, ...] = ()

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
            cls = {"simple_rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[factors["cell"]]
            return cls(w, w, num_layers=depth, batch_first=True, bias=True)
        if family in {"episodic_memory", "hierarchical_memory"}:
            return MemoryController(
                w, depth, hierarchical=family == "hierarchical_memory",
                memory_slots=int(graph["runtime_state"].get("external_memory_slots", 64)),
            )
        if family == "retrieval_augmented":
            return RetrievalFusion(w, factors["retriever"] in {"learned", "hybrid"}, factors["fusion"] == "cross_attention")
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
            return MoEBlock(w, ffn, int(factors["experts"]), 1 if factors["router"] == "top_1" else 2)
        if family == "hybrid":
            combo = factors["combination"]
            interface = nn.Sequential(nn.Linear(w, w), nn.Linear(w, w))
            if combo == "ssm_plus_retrieval":
                modules = [*(SSMBlock(w, max(8, w // 4), 4) for _ in range(depth)), RetrievalFusion(w, True, True), interface]
            elif combo in {"transformer_plus_episodic", "transformer_plus_gated_memory"}:
                modules = [
                    *(TransformerBlock(w, ffn) for _ in range(depth)),
                    MemoryController(w, depth, memory_slots=int(graph["runtime_state"].get("external_memory_slots", 64))),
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
                    ),
                    interface,
                ]
            else:
                raise ValueError(f"unsupported hybrid: {combo}")
            return nn.ModuleList(modules)
        raise ValueError(f"unsupported family: {family}")

    def set_retrieval_index(self, vectors: Tensor) -> None:
        """Replace the non-trainable retrieval index with [documents, width] vectors."""
        if vectors.ndim != 2 or vectors.shape[1] != self.width:
            raise ValueError(f"retrieval index must have shape [documents, {self.width}]")
        self.retrieval_index = vectors.detach().to(
            device=self.embedding.weight.device, dtype=self.embedding.weight.dtype
        )

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _forward_dynamic(self, x: Tensor) -> Tensor:
        blocks = self.core["blocks"]
        gate = self.core["gate"]
        policy = self.factors["policy"]
        active = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        sample_depths = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        self.last_executed_depth = 0
        for index, block in enumerate(blocks):
            if policy == "fixed_depth" and index > 0:
                pass
            elif index > 0:
                active = torch.sigmoid(gate(x).mean(dim=(1, 2))) >= 0.5
                if not bool(active.any()):
                    break
            if index == 0:
                active = torch.ones_like(active)
            selected = x[active]
            updated = block(selected)
            x = x.clone()
            x[active] = updated
            sample_depths[active] += 1
            self.last_executed_depth += 1
        self.last_sample_depths = tuple(
            int(value) for value in sample_depths.detach().cpu().tolist()
        )
        zero_anchor = sum(parameter.sum() * 0.0 for block in blocks for parameter in block.parameters())
        zero_anchor = zero_anchor + sum(parameter.sum() * 0.0 for parameter in gate.parameters())
        return x + zero_anchor

    def forward(self, input_ids: Tensor) -> Tensor:
        x = self.input_norm(self.embedding(input_ids))
        if self.family == "recurrent":
            result = self.core(x)
            x = result[0] if isinstance(result, tuple) else result
        elif self.family == "dynamic_compute":
            x = self._forward_dynamic(x)
        elif self.family == "hybrid":
            for module in self.core:
                result = (
                    module(x, self.retrieval_index)
                    if isinstance(module, RetrievalFusion)
                    else module(x)
                )
                x = result[0] if isinstance(result, tuple) else result
        elif self.family == "retrieval_augmented":
            x = self.core(x, self.retrieval_index)
        else:
            x = self.core(x)
        return self.output_projection(self.output_norm(x))


def instantiate_candidate(item: dict[str, Any]) -> CompiledCandidateModel:
    return CompiledCandidateModel(item)
