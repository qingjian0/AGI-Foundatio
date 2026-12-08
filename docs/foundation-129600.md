# Foundation: 129,600-parameter complete-core research specification

**Status:** design contract and falsification plan; not a trained model or a validated architecture.  
**Version:** Foundation (V0)  
**Hard budget:** exactly 129,600 trainable scalar parameters.

## 1. What the budget means

The number 129,600 is an exact count of trainable scalar degrees of freedom in the complete Foundation model. It is not a vocabulary size, a parameter target for one subnetwork, a count of named configuration fields, or a claim that 129,600 values are already useful.

The project has two separate exact-budget levels:

- **Foundation / Core AGI:** exactly 129,600 trainable scalar parameters.
- **Extended AGI:** exactly 129,600,000 trainable scalar parameters, which is 1,000 times the Foundation budget.

The numeric choice is recorded as design inspiration from *皇极经世书* (Huangji Jingshi Shu). That inspiration does not determine the architecture or demonstrate capability. Foundation candidates A and B are alternative 129,600-parameter designs; the 129,600,000-parameter Extended level is a separate target-only specification documented in [the Extended budget contract](extended-129600000.md). No Extended architecture or checkpoint is currently selected or validated.

The audit must include every value that can be changed by gradient descent, an optimizer, an online update rule, or another learning procedure:

- recurrent and feed-forward weights;
- embeddings and output projections;
- biases, gates, normalization scales and offsets;
- learned positional, temporal, memory, or initial-state vectors;
- learned routing, attention, retrieval, and auxiliary prediction heads;
- trainable tokenizer or modality components, if any.

Frozen constants, deterministic algorithms, and externally supplied data are not trainable parameters, but must be documented. No pretrained model, remote inference API, hidden learned tokenizer, or external trainable component may be smuggled into the Foundation forward path.

A tied parameter is counted once only if the exact same storage is used by all consumers and gradients/update rules accumulate into that shared storage. Copies initialized to the same values are separate parameters.

## 2. Candidate parameterizations

The original single 360 × 360 matrix proposal was rejected as an incomplete specification: it did not account for trainable input/output encoding or an explicit memory path. Two more complete byte-level candidates now each satisfy the exact budget:

- Candidate A: a 256 × 360 tied byte embedding/output table plus 52 × 360 and 360 × 52 low-rank recurrent factors.
- Candidate B: a 256 × 240 tied byte embedding/output table, a 240 × 240 full-rank recurrent transition, and two 22 × 240 query/key projections for associative episodic memory.

See [Candidate A](foundation-candidate-a.md) and [Candidate B](foundation-candidate-b.md) for equations, implementation details, and falsification plans. Neither is accepted as the Foundation architecture until direct matched-budget experiments decide between them or reject both.

The shared-state hypothesis remains important, but exact arithmetic alone does not justify an architecture. Input/output pathways, memory, all trainable parameters, and runtime state must be explicit. Any additional trainable scalar must be included in the same 129,600 budget.

## 3. Complete-core coverage contract

Foundation must specify and test the full cognitive cycle. These are required capabilities, not a commitment to thirteen isolated modules or thirteen parameter partitions.

| Capability | Minimum operational meaning | Required evidence |
|---|---|---|
| Input/perception | Convert observations and language into a usable internal signal | Robustness to paraphrase, noise, and input variation |
| Representation | Maintain state, attributes, concepts, and uncertainty | State probes; invariance and distinguishability tests |
| Relations/structure | Represent entities, relations, and changing configurations | Entity and relation OOD tests; permutation tests |
| Composition | Combine non-adjacent and hierarchical elements | Held-out composition families, not random sample splits |
| Logic/constraints | Track consistency, implications, and unknowns | Deduction, contradiction, and constraint-satisfaction tests |
| Causal/world model | Predict outcomes and distinguish observation from intervention | Interventional and counterfactual tests against known generators |
| Time/dynamics | Model temporal order, persistence, and delayed effects | Long-horizon prediction and temporal OOD |
| Memory | Store, retrieve, update, and consolidate experience | Delayed retrieval, interference, and capacity curves |
| Planning/agency | Select actions against goals and evaluate outcomes | Held-out environments and matched reactive baselines |
| Metacognition | Estimate uncertainty, detect failure, and abstain appropriately | Calibration, selective risk, and error-detection tests |
| Learning | Improve from examples and interaction | Learning curves, data efficiency, and mechanism-shift adaptation |
| Language | Understand and generate compositional language grounded in state and goals | Held-out syntax/semantics, instruction following, and grounded generation |
| Self-improvement | Propose, test, accept, or reject changes based on evidence | Controlled self-modification experiments with rollback and no metric gaming |

A capability is not covered merely because its name appears in documentation. Every row requires an executable path and a test that can fail.

## 4. Parameter registry and accounting

Before training, create a machine-readable registry with one row per unique trainable tensor:

- stable parameter ID;
- owning component and semantic role;
- shape and dtype;
- number of scalar elements;
- initialization rule;
- all consumers / sharing aliases;
- optimizer and update rule;
- checkpoint key;
- whether it is active in the forward path;
- tests that exercise it.

The sum of unique trainable scalar elements must equal exactly 129,600. The audit must also detect:

1. parameters registered but unused by the loss;
2. unregistered tensors that receive gradients;
3. accidental copies of allegedly shared weights;
4. trainable state outside the model object;
5. optimizer state incorrectly counted as model parameters;
6. frozen dependencies that contain pretrained knowledge.

The optimizer's moment estimates and runtime activation/cache memory are not model parameters, but must be reported separately in resource measurements.

## 5. Training contract

The training system must expose reproducible data provenance, task mixtures, sampling, loss weights, optimizer settings, update schedule, random seeds, and checkpoint lineage.

Training objectives should be multi-task and capability-grounded rather than a single language next-token loss. Candidate objective families include:

- observation/state reconstruction or prediction;
- transition and action-outcome prediction;
- relational and compositional consistency;
- logical constraint satisfaction;
- causal intervention prediction;
- temporal and long-horizon prediction;
- memory retrieval and interference resistance;
- goal-conditioned planning and value estimation;
- language understanding and grounded generation;
- uncertainty calibration and selective prediction.

These are candidate objectives, not a requirement to add one independent head per objective. Any learned head consumes the same 129,600 budget. Losses must be ablated to establish whether each contributes beyond added compute or data exposure.

Online learning must be tested for catastrophic forgetting, reward hacking, data leakage, and uncontrolled parameter drift. Checkpoint rollback and immutable experiment records are required.

## 6. Baselines and falsification

At minimum, compare the candidate against:

- parameter-matched MLP;
- parameter-matched GRU/recurrent baseline;
- low-rank recurrent model with matched total trainable parameters;
- sparse-composition or structured-composition baseline;
- simple symbolic/algorithmic baselines where the task permits;
- an oracle upper bound for synthetic environments.

Keep training data, compute budget, optimizer-search budget, and evaluation protocol comparable. Report parameter count and FLOPs separately.

The test suite must include:

- in-distribution learning and generalization;
- held-out combinations and hierarchical compositions;
- unseen entities, relations, and domains;
- causal intervention and counterfactual reasoning;
- partial observability and uncertainty;
- long-horizon prediction and planning;
- mechanism change and continual learning;
- language grounding and paraphrase robustness;
- ablations of shared recurrence, memory, objectives, and input/output pathways;
- at least five independent seeds for core comparisons, with mean, dispersion, and per-seed results.

A result that only succeeds on a hand-designed toy generator is evidence about that generator, not general intelligence.

## 7. Promotion gates

Foundation is not complete until all of the following are true:

1. The complete model and training code run locally without a cloud inference dependency.
2. The unique trainable-parameter audit returns exactly 129,600.
3. Every complete-core capability has an executable path and a failing-when-broken test.
4. Training is reproducible from recorded configuration and data provenance.
5. Matched baselines and ablations are run.
6. OOD, causal, temporal, continual-learning, and language-grounding results are reported without hiding failures.
7. Resource measurements include hardware, memory, latency, throughput, energy where measurable, and workload definitions.

Passing these gates establishes a validated Foundation research baseline. It does not, by itself, establish AGI.

## 8. Immediate research questions

1. Can one shared 360 × 360 recurrent bank support distinct but coordinated state, memory, causal, planning, and language operations without adding hidden trainable weights?
2. What fixed input/output encoding can preserve compositional language and grounded semantics without silently importing a pretrained model?
3. Does recurrence plus external episodic memory outperform a parameter-matched GRU and MLP on long-horizon, partially observed tasks?
4. Can the model infer causal mechanisms from a mixture of observational and intervention data, and detect when the mechanism is not identifiable?
5. Does any apparent compositional gain survive held-out rule families, multiple seeds, and matched compute?
6. Can online updates improve new-task performance without unacceptable forgetting or destabilizing previously learned capabilities?

These questions determine whether the candidate architecture survives. The parameter count does not predetermine the answer.
