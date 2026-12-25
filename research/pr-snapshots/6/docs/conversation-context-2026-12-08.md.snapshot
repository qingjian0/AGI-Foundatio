# Conversation Context: AGI-Foundatio (2026-12-08)

> Purpose: preserve the user-provided project direction and the actionable context from the 2026-12-08 ChatGPT conversation. This is a conversation handoff note, not a substitute for source code, experiment artifacts, or the canonical design documents.
>
> Scope: records user-visible project instructions, repository observations, decisions, open questions, and next actions. It intentionally excludes private system/developer instructions, hidden reasoning, credentials, and unrelated personal information.

## 1. User's operating directive

The user asked to operate in **Ω∞ MAX** mode, described as:

- 超界、超维、超微、超深、超研、超探、超驳、超速、超融、超构、超验、超进化.
- 全域穷索、全维穿透、底层溯源、递归推演、跨界融合、多路并行、极限突破.
- Deep research and exploration; continuous self-critique, falsification, and verification.
- Autonomous decision-making, problem solving, innovation, correction, and iterative improvement.
- Fast scheduling, effective parallelism, no redundant work, immediate validation, and continuous delivery.
- Do not spin without progress, repeat completed work, guess, or claim success without evidence.

For AGI-Foundatio, translate this into an evidence-driven engineering workflow:

1. Inspect repository state and reuse existing artifacts before proposing changes.
2. Break work into concrete, independently verifiable tasks.
3. Prefer implementation, experiments, tests, and measured results over planning-only output.
4. Explicitly distinguish hypotheses, implemented code, passing tests, trained checkpoints, measured capabilities, and demonstrated generalization.
5. Challenge conclusions with controls, ablations, held-out tests, multiple seeds, and reproducible artifacts.
6. Report blockers and tool/permission limitations honestly; never claim an operation or experiment ran unless its result is observable.
7. Preserve the user's intent while respecting repository permissions and review/merge safeguards.

## 2. User's immediate request in this conversation

The user said: **“继续AGI-Foundatio agi”**, asking to continue work on the GitHub repository and its AGI research program.

The user then explicitly requested: **“本对话所有上下文加入仓库 AGI-Foundatio”**.

This note is created to preserve that conversation context in the repository.

## 3. Repository identity and observed state

- Repository: https://github.com/qingjian0/AGI-Foundatio
- Default branch observed: `main`
- Main commit observed during this conversation: `0b780a22922fe7c947f25bb2e2de80127602dbaa`
- Repository is a research program for a native, general-purpose intelligence architecture, built through falsifiable hypotheses and reproducible experiments.
- The README explicitly states that no architecture, parameter count, fluent output, unit test, or narrow benchmark alone is evidence of AGI.
- The README describes the 129,600 figure as the exact trainable-parameter budget of Foundation, not proof that a trained model already exists.

### Existing repository structure observed

- `README.md`
- `docs/foundation-129600.md`
- `docs/foundation-candidate-a.md`
- `docs/foundation-candidate-b.md`
- `docs/cognitive-benchmark-v0.md`
- `docs/task-training-harness.md`
- `docs/training-harness.md`
- `src/agi_ai/foundation.py`
- `src/agi_ai/foundation_memory.py`
- `src/agi_ai/benchmark.py`
- `scripts/train_byte_lm.py`
- `scripts/train_task_model.py`
- `scripts/run_task_experiments.py`
- `scripts/diagnose_training_path.py`
- `tests/`
- `.github/workflows/ci.yml`
- `.github/workflows/task-experiments.yml`
- `experiments/foundation_candidate_a.json`
- `parameters/v1.0-basic-129600/registry.json`
- `versions/README.md`

## 4. Research architecture and claims recorded by the repository

The README describes the version ladder:

| Version | Role | Promotion principle |
|---|---|---|
| Foundation | Exactly 129,600 trainable scalar parameters; complete-core research baseline | Exact parameter audit, executable training path, capability tests |
| Extended | Expand capacity or computational operators after Foundation bottlenecks are demonstrated | Matched-budget and ablation evidence |
| General | Cross-domain learning, transfer, continual adaptation, autonomous task acquisition | Held-out domains and task families pass preregistered thresholds |
| Complete | Integrate learning, reasoning, planning, language, memory, self-improvement | Independent, reproducible evaluation |

Two executable Foundation candidates are documented:

- **Candidate A:** 360-dimensional recurrent state, tied 256-byte embedding/output table, rank-52 recurrent update.
- **Candidate B:** 240-dimensional recurrent state, tied 256-byte embedding/output table, full-rank recurrent transition, content-addressed episodic state memory.

Both are described as having the same exact 129,600 trainable-scalar budget. Neither is selected as the winner, and neither is validated as generally intelligent. The README says the comparison must use matched data, compute, seeds, and baselines. These are byte-level research models, not complete multimodal systems.

The repository's README describes Benchmark V0 as deterministic synthetic task generators for:
- delayed retrieval,
- held-out Boolean composition,
- explicit causal interventions,
- grid path planning,
- selective unknown answers.

It explicitly says this is a synthetic task scaffold and that no model had yet been trained or scored on it in the README snapshot. It also distinguishes the byte-LM trainer from the task-conditioned supervised trainer.

## 5. GitHub workflow and pull-request observations

During this conversation, the following repository state was queried from GitHub:

- Open pull request **#3**, titled in the latest workflow run as “Add reproducible matched-seed cognitive task experiments”.
- PR head branch: `research/task-experiments-v0`
- PR head commit: `98a54c4937d51de550d7981139dcb27592156ec8`
- PR base branch: `main`
- PR base SHA reported in the check-run payload: `78070206ead1ee4efe63bee93fd96565b0f58633` (this was the PR base snapshot in that payload; the subsequently queried current main branch SHA was `0b780a22922fe7c947f25bb2e2de80127602dbaa`).
- The PR was observed open, not merged.
- A Foundation validation workflow run was observed for that PR head.
- The `test` check was completed successfully.
- Several experiment-oriented checks in the inspected check-run response had conclusion `skipped`; therefore those checks must not be represented as completed experiments.
- The aggregate commit status endpoint returned `pending` with zero status entries at the time queried.
- The workflow-runs endpoint reported 70 total runs at the time queried.
- The branch list included `main`, `docs/v1-registry-and-version-contract`, `research/cognitive-benchmark-v0`, and `research/task-experiments-v0`.

**Important reconciliation:** An earlier assistant summary in the conversation characterized some experiment areas as “not ideal” or “not solved” and suggested multi-sample retrieval, recurrent-gain sweeps, gated/normalized recurrence, and a V1 benchmark as next work. Those are useful proposed research directions, but the available repository README and queried CI output do not establish quantitative benchmark conclusions for them. Treat them as hypotheses / next-step proposals until the underlying experiment artifacts and logs are inspected. Do not convert those earlier conversational statements into measured facts.

## 6. Proposed next research priorities

These are proposed work items, not claims that the work has already been performed:

1. **Reconstruct the current experiment evidence.**
   - Inspect PR #3's full diff, workflow configuration, run jobs, logs, artifacts, and generated result files.
   - Determine exactly which experiment jobs ran, skipped, failed, or produced usable metrics.
   - Identify the authoritative latest results and reproduce them before extending the matrix.

2. **Evaluate delayed and multi-item retrieval.**
   - Use multiple independent facts/items per sample and controlled distractors.
   - Vary delay, interference, item count, and retrieval query.
   - Compare Candidate A and B with matched training data, compute, seeds, and baselines.
   - Report exact-match accuracy, calibration/abstention where relevant, and uncertainty across seeds.

3. **Test recurrent dynamics rather than assuming a fix.**
   - Investigate recurrent gain, normalization, gating, and stability diagnostics only where supported by code-level hypotheses.
   - Use controlled ablations and matched parameter/compute budgets.
   - Avoid declaring any variant superior from a single seed or isolated task.

4. **Broaden the cognitive benchmark carefully.**
   - Consider held-out rule composition, causal interventions, counterfactuals, planning with obstacles, mechanism shifts, and selective unknown responses.
   - Keep train/validation/test generation separated to prevent leakage.
   - Preregister task splits and promotion thresholds before evaluating candidate models.

5. **Make a Foundation architecture decision from evidence.**
   - Retain both candidates until the comparison is sufficiently powered and reproducible.
   - Choose, revise, or reject candidates based on held-out results, not architectural preference.
   - Preserve a clear distinction between benchmark competence and general intelligence.

6. **Keep engineering delivery reproducible.**
   - Add/maintain deterministic seeds, configuration capture, environment metadata, artifact manifests, and machine-readable results.
   - Ensure CI smoke tests are labeled as pipeline checks, not capability demonstrations.
   - Update documentation only when supported by code, logs, and artifacts.

## 7. Explicit non-claims and guardrails

- This conversation did not establish that AGI has been achieved.
- A passing unit test or CI smoke test does not establish cognitive capability.
- A parameter-budget match does not establish model quality.
- A successful single-task or single-seed run does not establish generalization.
- Skipped experiment checks are not experiment results.
- No new model training run was launched in this conversation.
- No source-code implementation change or experiment result was produced in this conversation before this context note.
- No PR was merged during this conversation.
- The assistant's available GitHub connector did not expose a workflow-dispatch action in the inspected tool set; do not claim that the experiment workflow was manually dispatched.
- Any future autonomous actions must remain within the permissions actually available and should use reviewable commits/PRs for material changes.

## 8. Working handoff for the next session

Start by reading this file and the canonical docs listed above. Then inspect the current live repository state (branches, PR #3, latest workflow runs, jobs, logs, artifacts, and experiment outputs) because GitHub may have advanced since this note was written.

The first concrete deliverable should be an evidence ledger for the existing task-experiment pipeline:
- experiment/config identifier,
- candidate and parameter count,
- dataset/task split,
- random seed,
- training status,
- evaluation status,
- metrics and uncertainty,
- artifact/log locations,
- CI job/run URL,
- reproducibility status,
- known limitations.

Only after that ledger is accurate should new experiments or architecture modifications be selected.

---

*Conversation capture date: 2026-12-08. This file captures the relevant user-visible conversation and observed repository state at that time; it is not an automatically updating transcript.*
