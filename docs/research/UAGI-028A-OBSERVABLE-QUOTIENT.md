# UAGI-028A — Observable Quotient Belief States

**Status:** finite-state probabilistic-bisimulation partition refinement, quotient belief aggregation, quotient information gain, and deterministic diagnostics implemented. GitHub Actions run 48270732126 passed 115 tests, all smoke stages, and Ruff.
**Parent:** UAGI-028 exact finite-state Bayesian belief filter.
**Research question:** which hidden-state distinctions are actually identifiable under the agent's admissible sensing/action family, and which should be merged rather than represented as false precision?

## 1. Motivation

A posterior over simulator states is not automatically a useful knowledge state. Two simulator states may differ internally yet produce identical observation laws under every admissible future action sequence. If no allowed experiment can distinguish them, retaining their separate labels adds representational complexity without adding actionable knowledge.

UAGI-028 maintains a full latent-state posterior under a known model. UAGI-028A adds an explicit quotient over observationally equivalent states and computes entropy/information gain at that quotient level.

## 2. Implementation

Added to src/agi_ai/belief_state.py:

- ObservableQuotient: stores equivalence classes and state-to-class mapping.
- compute_observable_quotient: computes a coarsest finite partition using iterative probabilistic-bisimulation refinement.
- ObservableQuotient.aggregate: pushes a latent-state belief onto quotient classes.
- ObservableQuotient.entropy: measures uncertainty over observable classes.
- FiniteBeliefFilter.expected_quotient_information_gain: expected entropy reduction over quotient classes, distinct from full-state information gain.

Partition refinement begins by grouping states with identical current observation distributions. It repeatedly splits states when any admissible action induces a different joint distribution over next observation and next quotient class. Refinement stops at a fixed point.

This captures distinctions that are only exposed after multi-step action sequences while merging nuisance states that remain observationally equivalent.

## 3. Deterministic diagnostics

Script: scripts/evaluate_observable_quotient.py.

Case A — nuisance-state merging:
- Four latent states.
- Two pairs have identical current and future observation laws.
- Expected quotient: two observable classes.
- Within-class posterior mass changes do not change the quotient belief.
- Uniform prior over the four states yields quotient information gain ln(2) when red/blue observations identify the class.

Case B — delayed distinguishability:
- Two states initially emit the same observation.
- A probe action sends them to states with different observation laws.
- The quotient must separate them despite current observation aliasing.

These tests verify finite model semantics only; they do not establish that a neural model can learn the quotient from data.

## 4. Important distinctions

- Full-state entropy measures uncertainty over simulator labels.
- Quotient entropy measures uncertainty over distinctions supported by the admissible sensing/action family.
- Model uncertainty is separate from both and is not yet implemented.
- Ordinary expected information gain can reward identifying nuisance state labels; quotient information gain avoids counting distinctions removed by the observable equivalence relation.
- The quotient depends on the allowed action family. Expanding the sensing/action set can refine the partition.

The current algorithm assumes known finite transition and observation tables. Its exact partition refinement can be expensive as the state/action/observation spaces grow.

## 5. Next experiments

1. Compare full-state and quotient entropy on environments with large nuisance factors.
2. Add stochastic transition/emission tables and tolerance sensitivity analysis.
3. Validate quotient closure under rewards and task-relevant variables.
4. Learn approximate observable classes from interaction data rather than reading the exact simulator model.
5. Compare quotient information gain with full-state information gain, random exploration, and task-value-of-information.
6. Combine quotient beliefs with unknown transition-model posteriors and counterfactual planning.
7. Scale from finite symbolic observations to object-centric and continuous latent observations.

## 6. Research references

- Jiao, Ho, and Peng (2026), Observable Quotient World Models for Knowledge-State Abstraction under Partial Observability, Knowledge-Based Systems 351, 116768. https://doi.org/10.1016/j.knosys.2026.116768
- Chattopadhayay and Halder (2026), Belief-State Engine: Augmenting LLMs for Principled Planning Under Partial Observability. https://arxiv.org/abs/2609.10036
- Kumar et al. (2026), Towards a Belief-Based World Model for LLM Agents. https://arxiv.org/abs/2609.00455
- Kirchner, Purschke, and Knoll (2026), A Survey of World Models for Physical AI with Uncertainty Representation and Control. https://doi.org/10.1007/s44163-026-02122-1

## 7. Falsification criteria

The quotient abstraction is not useful if it merges states that require different optimal actions, fails to preserve task-relevant reward/dynamics, or produces no sample-efficiency or calibration advantage over the full-state posterior. Every claimed quotient must therefore be tested for reward and transition congruence, not just observation similarity.


## 8. CI diagnostic result

GitHub Actions run 48270732126 reports:
- 115 tests passed; one warning.
- Nuisance case: 4 latent labels reduced to 2 observable classes; both nuisance pairs merged.
- Quotient information gain: 0.693147 nats, matching ln(2).
- Multi-step case: initially aliased states were separated by the probe action sequence; all 4 states remained in distinct quotient classes.
- Ruff: all checks passed.

These results are deterministic implementation checks over tiny hand-specified finite models. They do not establish learned abstraction quality, reward congruence, or transfer to unseen environments.
