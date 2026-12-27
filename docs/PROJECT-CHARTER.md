# Project charter: an open-source intelligent system

> 来自 [PR #119](https://github.com/qingjian0/AGI-Foundatio/pull/119) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

**Status:** Initial project framing, reset on 2026-12-24. This is a goal statement, not an architecture decision or a claim that the repository already meets the goal.

## Vision

Build an open-source intelligent system that is deeply capable in code and mathematics. The long-term ambition is human-expert-level understanding and, eventually, performance beyond the best human experts.

The central aim is intelligence: the system should use what is known to reason about what is not yet known. It should be able to develop a new conjecture, algorithm, or explanation; check it with a rigorous proof, executable code, or a well-designed experiment; and revise its approach when the check exposes an error.

## First focus: code and mathematics

The first research focus is deep understanding of programming and mathematics, not a broad claim of general intelligence. “Understanding” must be demonstrated on problems that require structure and transfer, including:

- deriving consequences from definitions, constraints, and prior results;
- solving unfamiliar problems whose surface form differs from training examples;
- writing code that satisfies a specification, then debugging it from counterexamples and test failures;
- proposing useful conjectures, algorithms, or reductions;
- checking mathematical claims with proofs or counterexamples;
- checking computational claims with reproducible programs and experiments;
- explaining assumptions, uncertainty, and why a proposed answer follows.

This list defines directions for evaluation. It does not claim that any current model in this repository can perform them reliably.

## Research principles

1. **Measure capability, not appearance.** Fluent explanations and memorized solutions are insufficient evidence.
2. **Test novelty and transfer.** Separate familiar exercises from held-out structures, compositions, and problem families.
3. **Require checks.** Use proof obligations, executable specifications, counterexamples, test suites, or repeatable experiments appropriate to each claim.
4. **Keep the full record.** Report failures and negative results alongside successes.
5. **Compare fairly.** Fix data exposure, tools, compute, prompts, and scoring before comparing systems; include strong open baselines when a benchmark is ready.
6. **Make claims proportional to evidence.** Distinguish an idea, implementation, passing contract, limited pilot, replicated result, and demonstrated capability.
7. **Keep the work open and reproducible.** Preserve source, evaluation definitions, relevant artifacts, and enough run details for others to inspect and repeat results.

## What this charter does not decide

The charter does not choose a model architecture, parameter budget, training corpus, license, compute plan, benchmark, or release schedule. Those decisions should follow an explicit review of the current repository and be justified against the stated goal. Existing ANC, Foundation, memory, and architecture-search work remains repository history and research material; none is selected as the project direction by this page.

## Immediate project organization

Before adding another model family or experiment:

1. inventory existing code, experiments, evaluations, datasets, and workflow entry points;
2. identify which results have reproducible artifacts and which are only proposals or smoke tests;
3. map existing work to the code-and-mathematics goal, preserving useful evidence and marking unrelated or superseded work clearly;
4. define a small first evaluation with held-out problem structures, explicit success criteria, and proof/code/experiment checks;
5. select the first implementation path only after the evaluation and baselines are specified.

The next planning artifact should be an evidence inventory of the existing repository. It should not silently promote an architecture because it is already implemented or has many experiment files.

## One-sentence summary

Build an open-source intelligent system that first develops deep, verifiable understanding of code and mathematics, then uses that understanding to infer, create, test, and correct ideas beyond what it was directly taught.
