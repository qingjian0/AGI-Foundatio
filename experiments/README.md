# Experiment specifications

> 来自 [PR #119](https://github.com/qingjian0/AGI-Foundatio/pull/119) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

This directory contains machine-readable configurations and some measured comparison inputs. A JSON file is a specification unless it explicitly contains results and has a matching report with provenance.

## Architecture search

- `agi-10m-1000-registry-v1.json`, `agi-10m-1000-family-native-registry-v2.json`: candidate registries.
- `agi-10m-family-factor-schema-v1.json`, `agi-10m-family-contracts-v1.json`, `agi-10m-family-native-search-space-v2.json`: factors, contracts, and search space.
- `agi-100m-anc-omega-reference-v1.json`, `agi-100m-linear-attention-reference-v1.json`, `agi-100m-matched-family-reference-v1.json`: 100M family reference configurations.
- `agi-100m-four-family-full-context-optimizer-results-2026-12-19.json`: comparison input/result record; read its paired docs and exact run provenance.
- `foundation_candidate_a.json`: Foundation candidate configuration.

## Interpretation

- Registry size is not the number of implemented or trained candidates.
- A manifest parameter count is not a checkpoint or a capability score.
- Keep configurations immutable or versioned when results depend on them.
- Store detailed reports in `reports/` or `docs/research/` and link exact config hashes, source commit, run URL, data revision, and seeds.
