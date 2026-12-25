# Repository map and research status

This page is the entry point for navigating the repository. It separates the current integrated research line from earlier baselines, exploratory experiments, and evidence that is still pending review.

## Active research line

The current integrated architecture line is **ANC-Ω**, described in [ANC-Ω mainline](anc-omega-mainline.md). Its canonical model, trainer, and numerical oracle are:

- `src/agi_ai/anc_omega.py`: integrated model implementation.
- `scripts/train_agi_100m_linear_attention.py`: manifest-selected training entry point.
- `scripts/anc_certified_scan.py`: independent numerical oracle for the recurrent operator.

The roughly 100M parameter candidate has passed implementation and CPU execution checks recorded in the mainline document. Those checks establish that the code runs and satisfies specified contracts; they do not establish successful formal pretraining, general capability, long-context accuracy, or GPU throughput. Corpus release approval and matched, held-out training evidence remain promotion gates.

The earlier **Foundation** design is a separate exact-budget baseline, not the current active model. Its 129,600-parameter accounting and Candidate A/B designs remain useful reference material:

- [Foundation budget and promotion contract](foundation-129600.md)
- [Candidate A](foundation-candidate-a.md)
- [Candidate B](foundation-candidate-b.md)

The synthetic cognitive benchmark is a scaffold. Read its status and limitations in [Cognitive Benchmark V0](cognitive-benchmark-v0.md) before interpreting task results.

## Directory responsibilities

| Path | Responsibility | How to interpret it |
|---|---|---|
| `src/agi_ai/` | Reusable model, memory, benchmark, and training components | Integrated code should have a documented contract and tests |
| `scripts/` | Reproducible experiment and training entry points | Exploratory scripts are not promoted architectures |
| `tests/` | Unit and contract checks | Passing tests establish tested behavior, not capability |
| `docs/` | Architecture contracts, protocols, audits, and results | Prefer a dated result or explicit status over an undated claim |
| `docs/research/` | Detailed research records and experiment reports | Preserve negative results and scope limitations |
| `experiments/` | Machine-readable configurations and results | Keep seed, budget, data split, and code revision with each result |
| `corpus/` | Source registry, approval, and mixture manifests | A listed source is not approved until its evidence and decision are recorded |
| `parameters/` | Parameter and family definitions | Treat manifests as specifications until instantiated and audited |
| `reports/` | Generated summaries and review outputs | Generated output should identify its source revision |
| `notebooks/` | Interactive exploration and user-facing run entry points | Notebooks should point to canonical scripts and record runtime assumptions |
| `.github/workflows/` | CI and scheduled/on-demand experiment automation | Workflow success is pipeline evidence, not model validation |

## Evidence and promotion

Use these labels consistently in reports, PRs, and the README:

1. **Hypothesis**: a falsifiable proposal with controls and predicted outcomes.
2. **Implemented**: code exists and its intended interface is documented.
3. **Contract checked**: specified unit, numerical, replay, or integration checks pass.
4. **Pilot measured**: a limited run reports data, compute, seeds, and limitations.
5. **Validated**: matched controls, held-out evaluation, and required repetitions support the claim.
6. **Promoted**: the result is integrated into the canonical line after its release gates pass.

Do not promote a component because a synthetic probe or workflow passed alone. Preserve negative outcomes and state what they do and do not establish.

## Change and integration path

- Add exploratory work on a named research branch with a narrow question and a reproducible entry point.
- Record the exact code revision, data source/release, compute budget, seeds, controls, metrics, and failure conditions alongside results.
- Keep experiments outside the canonical model until their contracts and matched comparisons pass.
- Integrate validated components through the ANC-Ω model and trainer interfaces, with ablations and regression coverage.
- Update the mainline status and this map when the active implementation or promotion gates change.

For current integration details and the promotion order, use [ANC-Ω mainline](anc-omega-mainline.md). For project background and installation, use the root [README](../README.md).
