"""Identifiability-aware intervention selection and abstention (UAGI-017)."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, variance
from typing import Literal

World = Literal["latent_confounder", "mechanism_interaction"]
Intervention = Literal["observe", "randomize_x"]
Verdict = Literal["mechanism_effect", "no_detectable_effect", "underdetermined"]
WORLDS: tuple[World, ...] = ("latent_confounder", "mechanism_interaction")
INTERVENTIONS: tuple[Intervention, ...] = ("observe", "randomize_x")
STRATEGIES = ("max_disagreement", "random", "observe_only")


@dataclass(frozen=True)
class ObservationalCase:
    context: int
    intervention: int
    outcome: float


@dataclass(frozen=True)
class InterventionObservation:
    context: int
    assigned_intervention: int
    outcome: float
    randomized: bool


@dataclass(frozen=True)
class InterventionChoice:
    intervention: str
    disagreement: float
    cost: float
    score: float
    reason: str


@dataclass(frozen=True)
class EffectEstimate:
    context: int
    effect: float
    lower_abs_effect: float
    upper_abs_effect: float
    positive_count: int
    negative_count: int


@dataclass(frozen=True)
class InterventionEvaluation:
    intervention: str
    verdict: Verdict
    estimates: tuple[EffectEstimate, ...]
    reason: str


@dataclass(frozen=True)
class BenchmarkTrial:
    seed: int
    strategy: str
    world: str
    selected_intervention: str
    verdict: str


@dataclass(frozen=True)
class StrategySummary:
    strategy: str
    trials: int
    resolved_rate: float
    resolved_accuracy: float
    abstention_rate: float
    false_attribution_rate: float


@dataclass(frozen=True)
class UAGI017Report:
    seeds: tuple[int, ...]
    sample_count: int
    decision_threshold: float
    trials: tuple[BenchmarkTrial, ...]
    summaries: tuple[StrategySummary, ...]


def _validate_world(world: str) -> None:
    if world not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}")


def _validate_sample_count(sample_count: int) -> None:
    if not isinstance(sample_count, int) or sample_count < 32 or sample_count % 4:
        raise ValueError("sample_count must be a multiple of 4 and at least 32")


def generate_observational_pair(
    seed: int, *, sample_count: int = 128
) -> tuple[tuple[ObservationalCase, ...], tuple[ObservationalCase, ...]]:
    """Return identical observations from two different structural explanations."""
    _validate_sample_count(sample_count)
    rng = random.Random(seed)
    per_context = sample_count // 2
    observed: list[ObservationalCase] = []
    for context in (-1, 1):
        natural_x = [-1] * (per_context // 2) + [1] * (per_context // 2)
        rng.shuffle(natural_x)
        for intervention in natural_x:
            noise = rng.gauss(0.0, 0.2)
            observed.append(ObservationalCase(
                context, intervention,
                context + 0.5 * context * intervention + noise,
            ))
    rng.shuffle(observed)
    # Hidden z=c*x in the confounder world and direct c*x interaction in the
    # mechanism world induce exactly the same observational records.
    return tuple(observed), tuple(observed)


def generate_intervention_data(
    seed: int,
    world: World,
    intervention: Intervention,
    *,
    sample_count: int = 128,
) -> tuple[InterventionObservation, ...]:
    """Simulate passive data or randomized assignment; hide natural state z."""
    _validate_world(world)
    _validate_sample_count(sample_count)
    if intervention not in INTERVENTIONS:
        raise ValueError(f"intervention must be one of {INTERVENTIONS}")
    rng = random.Random(seed)
    per_context = sample_count // 2
    records: list[InterventionObservation] = []
    randomized = intervention == "randomize_x"
    for context in (-1, 1):
        natural_x = [-1] * (per_context // 2) + [1] * (per_context // 2)
        assigned_x = ([-1] * (per_context // 2) + [1] * (per_context // 2)
                      if randomized else list(natural_x))
        rng.shuffle(natural_x)
        if randomized:
            rng.shuffle(assigned_x)
        for natural, assigned in zip(natural_x, assigned_x):
            noise = rng.gauss(0.0, 0.2)
            if world == "latent_confounder":
                hidden_z = context * natural
                outcome = context + 0.5 * hidden_z + noise
            else:
                outcome = context + 0.5 * context * assigned + noise
            records.append(InterventionObservation(context, assigned, outcome, randomized))
    rng.shuffle(records)
    return tuple(records)


def _expected_treatment_effect(world: World, context: int) -> float:
    return 0.0 if world == "latent_confounder" else float(context)


def intervention_disagreement(intervention: Intervention) -> float:
    """Maximum difference between the hypotheses' predicted treatment contrasts."""
    if intervention == "observe":
        return 0.0
    if intervention == "randomize_x":
        return max(abs(
            _expected_treatment_effect("latent_confounder", context)
            - _expected_treatment_effect("mechanism_interaction", context)
        ) for context in (-1, 1))
    raise ValueError(f"intervention must be one of {INTERVENTIONS}")


def choose_intervention(
    available_interventions: tuple[Intervention, ...] = INTERVENTIONS,
    *,
    costs: dict[str, float] | None = None,
    minimum_disagreement: float = 1e-9,
) -> InterventionChoice:
    """Choose max predicted disagreement per cost, or abstain.

    This is not expected information gain or a guarantee of globally optimal design.
    """
    if len(set(available_interventions)) != len(available_interventions):
        raise ValueError("available_interventions must be unique")
    if any(item not in INTERVENTIONS for item in available_interventions):
        raise ValueError(f"available_interventions must be drawn from {INTERVENTIONS}")
    if not math.isfinite(minimum_disagreement) or minimum_disagreement < 0:
        raise ValueError("minimum_disagreement must be finite and non-negative")
    cost_map = costs or {"observe": 1.0, "randomize_x": 1.0}
    scored: list[tuple[float, float, str]] = []
    for item in available_interventions:
        cost = float(cost_map.get(item, 1.0))
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("intervention costs must be finite and positive")
        disagreement = intervention_disagreement(item)
        scored.append((disagreement / cost, disagreement, item))
    if not scored:
        return InterventionChoice("abstain", 0.0, 0.0, 0.0,
                                  "No intervention is available to distinguish the hypotheses.")
    score, disagreement, selected = max(scored, key=lambda item: (item[0], item[1], item[2]))
    cost = float(cost_map.get(selected, 1.0))
    if disagreement <= minimum_disagreement:
        return InterventionChoice("abstain", disagreement, cost, score,
                                  "Available actions have insufficient predicted disagreement.")
    return InterventionChoice(selected, disagreement, cost, score,
                              "Selected the action with largest predicted disagreement per cost.")


def evaluate_intervention(
    observations: tuple[InterventionObservation, ...],
    intervention: Intervention,
    *,
    decision_threshold: float = 0.5,
    confidence_z: float = 1.96,
    minimum_per_cell: int = 8,
) -> InterventionEvaluation:
    """Estimate stratified randomized effects and abstain when evidence is weak."""
    if intervention not in INTERVENTIONS:
        raise ValueError(f"intervention must be one of {INTERVENTIONS}")
    if not observations:
        raise ValueError("observations must not be empty")
    if not math.isfinite(decision_threshold) or decision_threshold <= 0:
        raise ValueError("decision_threshold must be finite and positive")
    if not math.isfinite(confidence_z) or confidence_z <= 0:
        raise ValueError("confidence_z must be finite and positive")
    if minimum_per_cell < 2:
        raise ValueError("minimum_per_cell must be at least 2")
    if intervention != "randomize_x" or not all(item.randomized for item in observations):
        return InterventionEvaluation(
            intervention, "underdetermined", (),
            "Passive observations cannot distinguish the observationally equivalent worlds.",
        )
    grouped: dict[tuple[int, int], list[float]] = defaultdict(list)
    for item in observations:
        if item.context not in (-1, 1) or item.assigned_intervention not in (-1, 1):
            raise ValueError("context and assigned_intervention must be -1 or 1")
        grouped[(item.context, item.assigned_intervention)].append(float(item.outcome))
    estimates: list[EffectEstimate] = []
    for context in (-1, 1):
        positive, negative = grouped[(context, 1)], grouped[(context, -1)]
        if len(positive) < minimum_per_cell or len(negative) < minimum_per_cell:
            return InterventionEvaluation(
                intervention, "underdetermined", tuple(estimates),
                "Insufficient randomized observations in at least one context/treatment cell.",
            )
        effect = mean(positive) - mean(negative)
        se = math.sqrt(variance(positive) / len(positive) + variance(negative) / len(negative))
        absolute = abs(effect)
        estimates.append(EffectEstimate(
            context, effect, max(0.0, absolute - confidence_z * se),
            absolute + confidence_z * se, len(positive), len(negative),
        ))
    if all(item.lower_abs_effect > decision_threshold for item in estimates):
        verdict: Verdict = "mechanism_effect"
        reason = "Both context strata show a randomized effect above the decision threshold."
    elif all(item.upper_abs_effect < decision_threshold for item in estimates):
        verdict = "no_detectable_effect"
        reason = ("No context stratum shows an effect above threshold; this does not prove "
                  "that a particular confounder caused the observational association.")
    else:
        verdict = "underdetermined"
        reason = "Uncertainty intervals do not support a decisive classification."
    return InterventionEvaluation(intervention, verdict, tuple(estimates), reason)


def _summarize_strategy(strategy: str, trials: tuple[BenchmarkTrial, ...]) -> StrategySummary:
    resolved = [item for item in trials if item.verdict != "underdetermined"]
    correct = sum(
        (item.world == "mechanism_interaction" and item.verdict == "mechanism_effect")
        or (item.world == "latent_confounder" and item.verdict == "no_detectable_effect")
        for item in resolved
    )
    wrong = len(resolved) - correct
    return StrategySummary(
        strategy, len(trials), len(resolved) / len(trials),
        correct / len(resolved) if resolved else 0.0,
        1.0 - len(resolved) / len(trials), wrong / len(trials),
    )


def run_uagi_017_benchmark(
    seeds: tuple[int, ...] = tuple(range(20)),
    *,
    sample_count: int = 128,
    decision_threshold: float = 0.5,
) -> UAGI017Report:
    """Compare active disagreement selection, random selection, and passive observation."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be integers")
    _validate_sample_count(sample_count)
    if not math.isfinite(decision_threshold) or decision_threshold <= 0:
        raise ValueError("decision_threshold must be finite and positive")
    rows: list[BenchmarkTrial] = []
    for seed in seeds:
        for world_index, world in enumerate(WORLDS):
            active_action = choose_intervention().intervention
            random_rng = random.Random(1_900_001 + seed * 37 + world_index * 101)
            random_action: Intervention = random_rng.choice(INTERVENTIONS)
            selected = {
                "max_disagreement": active_action,
                "random": random_action,
                "observe_only": "observe",
            }
            for strategy, action in selected.items():
                data = generate_intervention_data(
                    seed + 2_000_003 * world_index, world, action,
                    sample_count=sample_count,
                )
                result = evaluate_intervention(data, action, decision_threshold=decision_threshold)
                rows.append(BenchmarkTrial(seed, strategy, world, action, result.verdict))
    frozen = tuple(rows)
    summaries = tuple(_summarize_strategy(
        strategy, tuple(item for item in frozen if item.strategy == strategy)
    ) for strategy in STRATEGIES)
    return UAGI017Report(seeds, sample_count, decision_threshold, frozen, summaries)
