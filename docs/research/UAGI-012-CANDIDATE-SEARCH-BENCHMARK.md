# UAGI-012 — Candidate search under equal evaluation budgets

## Question

Does residual-guided feature search outperform random candidate selection and
a fixed hypothesis pool when the candidate-model evaluation budget is equal?

## Experimental design

`src/agi_ai/candidate_search_benchmark.py` defines four synthetic hidden
mechanisms over a finite grammar: a context main effect, an intervention main
effect, a context/intervention interaction, and a squared intervention term.
For each seed and target mechanism, 32 discovery cases and 32 held-out cases
are sampled from disjoint numeric ranges.

Three strategies are compared:

1. **Failure-guided:** rank residual-correction terms by discovery-set
   explained residual energy and retain the top K.
2. **Random:** sample K grammar terms using a deterministic seed.
3. **Fixed pool:** evaluate K predeclared main-effect terms.

Each strategy fits and scores exactly K candidate models. The additional
feature-scan cost is reported separately: guided search scans the full declared
grammar; random and fixed search inspect K terms. This distinction prevents
candidate-model budget equality from being misrepresented as equal total
computation.

## Metrics

- Target-term recall: selected set contains the known generating term.
- Discovery admission: selected candidate beats the zero baseline on discovery.
- False-admission rate: among discovery-admitted trials, fraction that fail to
  improve held-out MSE.
- Positive held-out gain rate and mean held-out MSE gain.
- Mean feature terms scanned and candidate models scored.

The held-out split is used only after candidate selection and fitting. It does
not affect term ranking, coefficient fitting, or candidate choice.

## Limits and interpretation

The generator is known to belong to the finite grammar. This is a controlled
algorithm check, not open-world mechanism discovery. A finite synthetic
benchmark cannot establish causal validity, robustness under real noise, or
general intelligence. Guided search inspects more feature terms than the
baselines, so only candidate-model evaluations—not total arithmetic—are held
equal. Follow-up work should vary noise, sample size, grammar size, and
distribution shift, and report uncertainty across seeds.

## Reproducibility

The default benchmark uses seeds 0–19 and K=2. All data and random selection
are deterministic for a given seed. Tests assert deterministic outputs,
equal candidate-model scoring budgets, and recovery of each generating term
by the guided feature-ranking procedure.
## Running the benchmark

From the repository root:

```bash
python scripts/run_candidate_search_benchmark.py --seed-count 20 --candidate-budget 2
```

The command emits JSON summaries for each strategy. CI runs this same default
configuration so benchmark output is attached to the validation job logs.
