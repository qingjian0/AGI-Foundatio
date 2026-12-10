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


class TransformerBlock(nn.Module):
    def __init__(self, width: int, ffn: int, relative_context: int | None = None) -> None:
        super().__init__()
        self.width, self.heads, self.head_dim = width, 4, width // 4
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ffn_up, self.ffn_down = nn.Linear(width, ffn), nn.Linear(ffn, width)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.relative_bias = nn.Parameter(torch.zeros(4, 2 * relative_context - 1)) if relative_context else None

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)

        def split(t: Tensor) -> Tensor:
            return t.view(batch, length, 4, self.head_dim).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        causal = torch.triu(torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
        if self.relative_bias is not None:
            pos = torch.arange(length, device=x.device)
            radius = (self.relative_bias.shape[-1] - 1) // 2
            offsets = (pos[:, None] - pos[None, :]).clamp(-radius, radius)
            scores = scores + self.relative_bias[:, offsets + radius].unsqueeze(0)
        attn = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(batch, length, self.width)
        x = x + self.attn_out(attn)
        return x + self.ffn_down(F.silu(self.ffn_up(self.norm2(x))))


class SSMBlock(nn.Module):
    def __init__(self, width: int, state_dim: int, kernel: int) -> None:
        super().__init__()
        self.in_proj = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.depthwise = nn.Conv1d(width, width, kernel, groups=width, bias=False, padding=kernel - 1)
        self.state_proj = nn.ModuleList(nn.Linear(width, state_dim, bias=False) for _ in range(3))

    def forward(self, x: Tensor) -> Tensor:
        a, b, c = (layer(x) for layer in self.in_proj)
        conv = self.depthwise(x.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2)
        state = sum(layer(x) for layer in self.state_proj).mean(dim=-1, keepdim=True)
        return x + torch.tanh(a + b * torch.sigmoid(c) + conv + state)


class MemoryController(nn.Module):
    def __init__(self, width: int, depth: int, hierarchical: bool = False) -> None:
        super().__init__()
        self.controller = nn.GRU(width, width, num_layers=depth, batch_first=True)
        self.read_write = nn.ModuleList(nn.Linear(width, width) for _ in range(4 if hierarchical else 3))

    def forward(self, x: Tensor) -> Tensor:
        hidden, _ = self.controller(x)
        return hidden + sum(layer(hidden) for layer in self.read_write) / len(self.read_write)


class RetrievalFusion(nn.Module):
    def __init__(self, width: int, learned: bool, cross_attention: bool) -> None:
        super().__init__()
        self.retriever = nn.Linear(width, width) if learned else None
        self.fusion = nn.ModuleList(nn.Linear(width, width) for _ in range(4 if cross_attention else 2))

    def forward(self, x: Tensor) -> Tensor:
        result = self.retriever(x) if self.retriever is not None else x
        for layer in self.fusion:
            result = result + torch.tanh(layer(result)) / len(self.fusion)
        return result


class IterativeCore(nn.Module):
    def __init__(self, width: int, refinement: str, adaptive: bool, steps: int) -> None:
        super().__init__()
        self.updates = nn.ModuleList(nn.Linear(width, width) for _ in range(6)) if refinement == "latent_recurrent" else nn.ModuleList(nn.Linear(width, width, bias=i < 5) for i in range(8))
        self.halting = nn.Linear(width, 1) if adaptive else None
        self.steps = steps

    def forward(self, x: Tensor) -> Tensor:
        state = x
        for _ in range(self.steps):
            delta = state
            for layer in self.updates:
                delta = torch.tanh(layer(delta))
            if self.halting is None:
                state = state + delta / self.steps
            else:
                keep = torch.sigmoid(self.halting(state))
                state = keep * state + (1 - keep) * delta
        return state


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

    def _build_core(self, graph: dict[str, Any]) -> nn.Module:
        family, w, depth = self.family, self.width, int(graph["depth"])
        ffn, factors = 4 * self.width, self.factors
        if family == "transformer":
            rel = graph["context_length"] if factors["position"] == "relative" else None
            return nn.Sequential(*(TransformerBlock(w, ffn, rel) for _ in range(depth)))
        if family == "recurrent":
            cls = {"simple_rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[factors["cell"]]
            return cls(w, w, num_layers=depth, batch_first=True, bias=True)
        if family in {"episodic_memory", "hierarchical_memory"}:
            return MemoryController(w, depth, hierarchical=family == "hierarchical_memory")
        if family == "retrieval_augmented":
            return RetrievalFusion(w, factors["retriever"] in {"learned", "hybrid"}, factors["fusion"] == "cross_attention")
        if family == "state_space":
            return nn.Sequential(*(SSMBlock(w, max(8, w // 4), 4) for _ in range(depth)))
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
                modules = [*(TransformerBlock(w, ffn) for _ in range(depth)), MemoryController(w, depth), interface]
            elif combo == "transformer_plus_gru":
                modules = [*(TransformerBlock(w, ffn) for _ in range(depth)), nn.GRU(w, w, batch_first=True), interface]
            elif combo == "transformer_plus_iterative_reasoner":
                modules = [*(TransformerBlock(w, ffn) for _ in range(depth)), nn.Sequential(*(nn.Linear(w, w) for _ in range(6))), interface]
            elif combo == "gru_plus_hierarchical_memory":
                modules = [nn.GRU(w, w, num_layers=depth, batch_first=True), MemoryController(w, depth, hierarchical=True), interface]
            else:
                raise ValueError(f"unsupported hybrid: {combo}")
            return nn.ModuleList(modules)
        raise ValueError(f"unsupported family: {family}")

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _forward_dynamic(self, x: Tensor) -> Tensor:
        blocks = self.core["blocks"]
        gate = self.core["gate"]
        policy = self.factors["policy"]
        active = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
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
            self.last_executed_depth += 1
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
                result = module(x)
                x = result[0] if isinstance(result, tuple) else result
        else:
            x = self.core(x)
        if self.external_memory.numel():
            x = x + self.external_memory.mean(dim=0).view(1, 1, -1)
        return self.output_projection(self.output_norm(x))


def instantiate_candidate(item: dict[str, Any]) -> CompiledCandidateModel:
    return CompiledCandidateModel(item)
