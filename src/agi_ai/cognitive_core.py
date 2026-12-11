"""A 129,600-parameter cognitive-loop candidate (V1).

This is an auditable research prototype, not a claim of general intelligence.
It consumes 64-dimensional observation features and keeps episodic memory as
explicit runtime state; runtime memory is not counted as trainable parameters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

COGNITIVE_PARAMETER_BUDGET = 129_600
OBSERVATION_SIZE = 64
WORKSPACE_SIZE = 128
MEMORY_SLOTS = 8
ACTION_COUNT = 8
PLANNING_HORIZONS = 7

MODULE_BUDGETS = {
    "perception": 30_720,
    "workspace": 24_576,
    "memory": 18_432,
    "world_model": 16_384,
    "reasoning": 12_288,
    "planner": 8_192,
    "value": 8_192,
    "metacognition": 10_816,
}


def _initialize(weight: nn.Parameter) -> None:
    nn.init.xavier_uniform_(weight)


@dataclass(frozen=True)
class CognitiveRuntimeState:
    """Non-parameter state carried between environment observations."""

    workspace: Tensor
    memory: Tensor
    memory_valid: Tensor
    cursor: int
    previous_prediction: Tensor | None


@dataclass(frozen=True)
class CognitiveStepOutput:
    """Observable outputs from one perception/decision/prediction cycle."""

    action_logits: Tensor
    plan_scores: Tensor
    selected_action: Tensor
    predicted_observation: Tensor
    value: Tensor
    uncertainty: Tensor
    prediction_error: Tensor
    revision_strength: Tensor
    revision_confidence: Tensor
    perception_confidence: Tensor
    retrieval_weights: Tensor
    workspace: Tensor


class PerceptionEncoder(nn.Module):
    """Encode observation features into a confidence-modulated shared latent."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Parameter(torch.empty(WORKSPACE_SIZE, OBSERVATION_SIZE))
        self.refinement = nn.Parameter(torch.empty(WORKSPACE_SIZE, WORKSPACE_SIZE))
        self.confidence = nn.Parameter(torch.empty(48, WORKSPACE_SIZE))
        for parameter in self.parameters():
            _initialize(parameter)

    def forward(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        encoded = torch.tanh(F.linear(observation, self.encoder))
        refined = torch.tanh(F.linear(encoded, self.refinement))
        confidence = torch.sigmoid(
            F.linear(refined, self.confidence).mean(dim=-1, keepdim=True)
        )
        return refined * (0.5 + confidence), confidence


class WorkspaceUpdater(nn.Module):
    """Integrate recurrent task state, direct observation, perception and memory."""

    def __init__(self) -> None:
        super().__init__()
        self.state_update = nn.Parameter(torch.empty(WORKSPACE_SIZE, WORKSPACE_SIZE))
        self.observation_skip = nn.Parameter(torch.empty(WORKSPACE_SIZE, OBSERVATION_SIZE))
        for parameter in self.parameters():
            _initialize(parameter)

    def forward(
        self,
        previous: Tensor,
        observation: Tensor,
        percept: Tensor,
        memory_read: Tensor,
    ) -> Tensor:
        recurrent = F.linear(previous, self.state_update)
        sensory_skip = F.linear(observation, self.observation_skip)
        return torch.tanh(recurrent + sensory_skip + percept + memory_read)


class EpisodicMemoryController(nn.Module):
    """Content-addressed read and gated write over a bounded runtime memory."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.empty(64, WORKSPACE_SIZE))
        self.key = nn.Parameter(torch.empty(64, WORKSPACE_SIZE))
        self.write_gate = nn.Parameter(torch.empty(16, WORKSPACE_SIZE))
        for parameter in self.parameters():
            _initialize(parameter)

    def retrieve(
        self, query_source: Tensor, memory: Tensor, memory_valid: Tensor
    ) -> tuple[Tensor, Tensor]:
        query = F.linear(query_source, self.query)
        keys = F.linear(memory, self.key)
        scores = torch.einsum("bd,bmd->bm", query, keys) / math.sqrt(64.0)
        masked_scores = scores.masked_fill(~memory_valid, -1.0e4)
        weights = torch.softmax(masked_scores, dim=-1) * memory_valid.to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        return torch.einsum("bm,bmd->bd", weights, memory), weights

    def write(
        self,
        memory: Tensor,
        memory_valid: Tensor,
        cursor: int,
        content: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        gate = torch.sigmoid(
            F.linear(content, self.write_gate).mean(dim=-1, keepdim=True)
        )
        slot = F.one_hot(
            torch.tensor(cursor, device=memory.device), num_classes=MEMORY_SLOTS
        ).to(memory.dtype).view(1, MEMORY_SLOTS, 1)
        previous_slot = memory[:, cursor, :]
        updated_slot = gate * content + (1.0 - gate) * previous_slot
        updated_memory = memory * (1.0 - slot) + updated_slot.unsqueeze(1) * slot
        valid_slot = slot.squeeze(-1).to(torch.bool)
        updated_valid = memory_valid | valid_slot
        return updated_memory, updated_valid, gate


class WorldModel(nn.Module):
    """Predict a next latent state conditioned on the selected action embedding."""

    def __init__(self) -> None:
        super().__init__()
        self.transition = nn.Parameter(torch.empty(WORKSPACE_SIZE, WORKSPACE_SIZE))
        _initialize(self.transition)

    def forward(self, state: Tensor, action_embedding: Tensor) -> Tensor:
        return torch.tanh(F.linear(state, self.transition) + action_embedding)


class CompositionalReasoner(nn.Module):
    """A tied analysis/synthesis map for composing and reintegrating features."""

    def __init__(self) -> None:
        super().__init__()
        self.composition = nn.Parameter(torch.empty(96, WORKSPACE_SIZE))
        _initialize(self.composition)

    def forward(self, state: Tensor) -> Tensor:
        analysis = torch.tanh(F.linear(state, self.composition))
        synthesis = F.linear(analysis, self.composition.t())
        return torch.tanh(state + synthesis / math.sqrt(96.0))


class ActionPlanner(nn.Module):
    """Score eight candidate actions over a seven-position horizon lattice."""

    def __init__(self) -> None:
        super().__init__()
        self.action_embeddings = nn.Parameter(torch.empty(ACTION_COUNT, WORKSPACE_SIZE))
        self.horizon_scores = nn.Parameter(
            torch.empty(ACTION_COUNT * PLANNING_HORIZONS, WORKSPACE_SIZE)
        )
        for parameter in self.parameters():
            _initialize(parameter)

    def forward(self, state: Tensor) -> tuple[Tensor, Tensor]:
        lattice = F.linear(state, self.horizon_scores).view(
            -1, ACTION_COUNT, PLANNING_HORIZONS
        )
        action_affinity = state @ self.action_embeddings.t() / math.sqrt(WORKSPACE_SIZE)
        scores = lattice.mean(dim=-1) + action_affinity
        return scores, lattice


class ValueUncertaintyEstimator(nn.Module):
    """Estimate expected outcome value and a positive uncertainty proxy."""

    def __init__(self) -> None:
        super().__init__()
        self.value_projection = nn.Parameter(torch.empty(32, WORKSPACE_SIZE))
        self.uncertainty_projection = nn.Parameter(torch.empty(32, WORKSPACE_SIZE))
        for parameter in self.parameters():
            _initialize(parameter)

    def forward(self, state: Tensor) -> tuple[Tensor, Tensor]:
        value_features = torch.tanh(F.linear(state, self.value_projection))
        uncertainty_features = torch.tanh(F.linear(state, self.uncertainty_projection))
        value = value_features.mean(dim=-1)
        uncertainty = F.softplus(uncertainty_features.mean(dim=-1))
        return value, uncertainty


class MetacognitiveMonitor(nn.Module):
    """Detect prediction error, generate a correction code and calibrate revision."""

    def __init__(self) -> None:
        super().__init__()
        self.monitor = nn.Parameter(torch.empty(64, 2 * OBSERVATION_SIZE))
        self.correction_down = nn.Parameter(torch.empty(16, 64))
        self.correction_up = nn.Parameter(torch.empty(64, 16))
        self.calibration = nn.Parameter(torch.empty(24, 24))
        for parameter in self.parameters():
            _initialize(parameter)

    def forward(
        self, state: Tensor, observation: Tensor, prediction_error: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        monitor_input = torch.cat([prediction_error.abs(), observation], dim=-1)
        monitored = torch.tanh(F.linear(monitor_input, self.monitor))
        code = torch.tanh(F.linear(monitored, self.correction_down))
        correction = torch.tanh(F.linear(code, self.correction_up))
        correction = correction.repeat_interleave(2, dim=-1)
        calibration_features = F.linear(monitored[:, :24], self.calibration)
        confidence = torch.sigmoid(
            calibration_features.mean(dim=-1, keepdim=True)
        )
        revised = state + correction * confidence / math.sqrt(WORKSPACE_SIZE)
        strength = correction.abs().mean(dim=-1) * confidence.squeeze(-1)
        return revised, strength, confidence.squeeze(-1), monitored


class ACognitiveCore(nn.Module):
    """129.6K cognitive-loop candidate; A0 remains a separate baseline.

    Input observations are float feature vectors of width 64. The caller owns
    environment stepping and passes the returned runtime state into the next
    call. The eight-slot episodic memory is runtime state, not trainable weight.
    """

    def __init__(self) -> None:
        super().__init__()
        self.perception = PerceptionEncoder()
        self.workspace_updater = WorkspaceUpdater()
        self.memory_controller = EpisodicMemoryController()
        self.world_model = WorldModel()
        self.reasoner = CompositionalReasoner()
        self.planner = ActionPlanner()
        self.value_estimator = ValueUncertaintyEstimator()
        self.metacognition = MetacognitiveMonitor()
        if self.count_parameters() != COGNITIVE_PARAMETER_BUDGET:
            raise RuntimeError(
                f"cognitive parameter budget mismatch: {self.count_parameters()} "
                f"!= {COGNITIVE_PARAMETER_BUDGET}"
            )

    def count_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def parameter_manifest(self) -> dict[str, object]:
        module_counts = {
            "perception": sum(p.numel() for p in self.perception.parameters()),
            "workspace": sum(p.numel() for p in self.workspace_updater.parameters()),
            "memory": sum(p.numel() for p in self.memory_controller.parameters()),
            "world_model": sum(p.numel() for p in self.world_model.parameters()),
            "reasoning": sum(p.numel() for p in self.reasoner.parameters()),
            "planner": sum(p.numel() for p in self.planner.parameters()),
            "value": sum(p.numel() for p in self.value_estimator.parameters()),
            "metacognition": sum(p.numel() for p in self.metacognition.parameters()),
        }
        tensors = [
            {
                "name": name,
                "shape": list(parameter.shape),
                "numel": parameter.numel(),
                "owner": name.split(".", maxsplit=1)[0],
                "trainable": parameter.requires_grad,
            }
            for name, parameter in self.named_parameters()
        ]
        return {
            "budget": COGNITIVE_PARAMETER_BUDGET,
            "trainable_scalars": self.count_parameters(),
            "module_budgets": dict(MODULE_BUDGETS),
            "module_counts": module_counts,
            "tensors": tensors,
            "unique_tensor_count": len(tensors),
            "shared_tensor_uses": {
                "perception.encoder": ["observation encoding", "observation decoding"]
            },
            "observation_feature_size": OBSERVATION_SIZE,
            "workspace_size": WORKSPACE_SIZE,
            "runtime_memory_slots": MEMORY_SLOTS,
            "runtime_memory_parameters": 0,
            "action_count": ACTION_COUNT,
            "planning_horizons": PLANNING_HORIZONS,
            "external_pretrained_components": False,
        }

    def initial_state(
        self, batch_size: int, *, device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> CognitiveRuntimeState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        reference = next(self.parameters())
        target_device = reference.device if device is None else device
        target_dtype = reference.dtype if dtype is None else dtype
        workspace = torch.zeros(
            batch_size, WORKSPACE_SIZE, device=target_device, dtype=target_dtype
        )
        memory = torch.zeros(
            batch_size, MEMORY_SLOTS, WORKSPACE_SIZE,
            device=target_device, dtype=target_dtype,
        )
        memory_valid = torch.zeros(
            batch_size, MEMORY_SLOTS, device=target_device, dtype=torch.bool
        )
        return CognitiveRuntimeState(
            workspace=workspace,
            memory=memory,
            memory_valid=memory_valid,
            cursor=0,
            previous_prediction=None,
        )

    def step(
        self, observation: Tensor, state: CognitiveRuntimeState | None = None
    ) -> tuple[CognitiveStepOutput, CognitiveRuntimeState]:
        if observation.ndim != 2 or observation.shape[-1] != OBSERVATION_SIZE:
            raise ValueError(
                f"observation must have shape [batch, {OBSERVATION_SIZE}]"
            )
        if not observation.is_floating_point():
            raise TypeError("observation must be a floating-point feature tensor")
        batch_size = observation.shape[0]
        if state is None:
            state = self.initial_state(batch_size, device=observation.device,
                                       dtype=observation.dtype)
        if state.workspace.shape != (batch_size, WORKSPACE_SIZE):
            raise ValueError("runtime workspace shape does not match observation batch")
        if state.memory.shape != (batch_size, MEMORY_SLOTS, WORKSPACE_SIZE):
            raise ValueError("runtime memory shape is invalid")
        if state.memory_valid.shape != (batch_size, MEMORY_SLOTS):
            raise ValueError("runtime memory validity shape is invalid")
        if not 0 <= state.cursor < MEMORY_SLOTS:
            raise ValueError("runtime memory cursor is out of range")
        if (
            state.previous_prediction is not None
            and state.previous_prediction.shape != observation.shape
        ):
            raise ValueError("previous prediction shape does not match observation")

        if state.previous_prediction is None:
            prediction_error = torch.zeros_like(observation)
        else:
            prediction_error = observation - state.previous_prediction

        percept, perception_confidence = self.perception(observation)
        memory_read, retrieval_weights = self.memory_controller.retrieve(
            percept, state.memory, state.memory_valid
        )
        workspace = self.workspace_updater(
            state.workspace, observation, percept, memory_read
        )
        reasoned = self.reasoner(workspace)
        revised, revision_strength, revision_confidence, _ = self.metacognition(
            reasoned, observation, prediction_error
        )

        action_logits, plan_scores = self.planner(revised)
        selected_action = action_logits.argmax(dim=-1)
        selected_embedding = self.planner.action_embeddings.index_select(
            0, selected_action
        )
        next_latent = self.world_model(revised, selected_embedding)
        # The perception encoder is tied as the observation decoder.
        predicted_observation = next_latent @ self.perception.encoder

        value, uncertainty = self.value_estimator(revised)
        memory, memory_valid, _ = self.memory_controller.write(
            state.memory, state.memory_valid, state.cursor, revised
        )
        next_state = CognitiveRuntimeState(
            workspace=revised,
            memory=memory,
            memory_valid=memory_valid,
            cursor=(state.cursor + 1) % MEMORY_SLOTS,
            previous_prediction=predicted_observation,
        )
        output = CognitiveStepOutput(
            action_logits=action_logits,
            plan_scores=plan_scores,
            selected_action=selected_action,
            predicted_observation=predicted_observation,
            value=value,
            uncertainty=uncertainty,
            prediction_error=prediction_error,
            revision_strength=revision_strength,
            revision_confidence=revision_confidence,
            perception_confidence=perception_confidence.squeeze(-1),
            retrieval_weights=retrieval_weights,
            workspace=revised,
        )
        return output, next_state
