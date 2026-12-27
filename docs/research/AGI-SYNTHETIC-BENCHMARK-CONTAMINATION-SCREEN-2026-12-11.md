# Synthetic benchmark contamination screen — 2026-12-11

## Result

The frozen training split was screened against the project's deterministic synthetic benchmark prompts using both normalized exact matching and per-document shingle containment.

- Workflow: [Run 48747494033](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48747494033)
- Artifact: `16502419658`, `agi-100m-synthetic-contamination-screen`
- Artifact SHA-256: `dcc7d6a340ec958dbd6f4d5e82da2b82f5b6f71825b9567e57fac28e2a1a2341`
- Training corpus: 1,507,332 documents
- Benchmark prompts: 2,711 unique records
- Normalized exact matches: 0
- Near-overlap flags: 0
- Near-overlap method: 8-token/character shingles, containment measured within one corpus document
- Threshold: 0.8

## Frozen input provenance

- Corpus-producing run: `48709244802`
- Corpus split: `train`
- Corpus SHA-256: `6df4094d2bd16f8adb948ddbca2d33a6b58f75d08d031c4746d7ecb64278c672`
- Benchmark generator: `agi_ai.benchmark.build_suite`
- Benchmark seeds: 17, 29, 43
- Examples per task, split, and seed: 256
- Benchmark SHA-256: `14154d272c64adf42c74c6fea84525605d6e1864de9c08c83a8c66308497a50a`

## Interpretation

No exact or threshold-level near-overlap was found between this frozen training split and the project's own deterministic synthetic benchmark prompts under the specified normalization and shingling rules.

This is not a global corpus-cleanliness certificate. The scan did not include external public benchmark suites, semantic embeddings, paraphrase detection, or source-level provenance review. Short queries below eight tokens/characters are represented by a whole-query shingle, so embedded partial matches can be missed. The scanner flags candidates and does not modify corpus data.

## Next contamination gate

1. Maintain a versioned registry of external public benchmarks relevant to each task family.
2. Record dataset revision, license, source URL, split, and content hashes before scanning.
3. Add normalized n-gram and semantic-neighbor review as separate gates; do not collapse heuristic matches into confirmed contamination.
4. Preserve this report with the exact corpus and benchmark hashes whenever either input changes.
