# AGI corpus source audit v1

**Status:** metadata and config-name corrections committed; no source export or corpus download performed.

## Findings

The initial registry labeled two FineWeb2 configs as Simplified and Traditional Chinese and assigned an English config to FineWeb2. The pinned upstream README does not support those labels:
- FineWeb2 exposes Mandarin as `cmn_Hani`, not `cmn_Hans`.
- FineWeb2 exposes Cantonese as `yue_Hani`; this is Cantonese data, not a Traditional-Mandarin subset.
- The FineWeb2 README has no `eng_Latn` config. English is provided by the separate `HuggingFaceFW/fineweb` dataset, whose pinned card declares the `default` config.

## Corrected active source allocation

| Category | Source | Config | Target bytes |
|---|---|---|---:|
| Chinese | HuggingFaceFW/fineweb-2 | cmn_Hani | 550,000,000 |
| Chinese | HuggingFaceFW/fineweb-2 | yue_Hani | 150,000,000 |
| English | HuggingFaceFW/fineweb-edu | default | 250,000,000 |
| English | HuggingFaceFW/fineweb | default | 150,000,000 |

The Chinese category remains 700,000,000 bytes (35% of the 2B-byte plan). It now explicitly combines Mandarin and Cantonese rather than asserting a Simplified/Traditional split that the source does not provide. English remains 400,000,000 bytes (20%).

## Pinned upstream metadata observed

| Dataset | Revision SHA | Visibility | Gating | Declared license |
|---|---|---|---|---|
| HuggingFaceFW/fineweb-2 | `af9c13333eb981300149d5ca60a8e9d659b276b9` | public | false | ODC-BY |
| HuggingFaceFW/fineweb | `9bb295ddab0e05d785b879661af7260fed5140fc` | public | false | ODC-BY |
| HuggingFaceFW/fineweb-edu | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | public | false | ODC-BY |

FineWeb2 README declares the record fields `text`, `id`, `url`, `language`, and `language_score`, matching the exporter’s text and metadata extraction path. Dataset Viewer returned upstream HTTP 503 for config inspection during this audit, so the config evidence comes from the pinned dataset card rather than a successful Viewer query.

## Selector correction

The long-tail FineWeb2 selector now excludes `cmn`, `zho`, `yue`, and `eng` config prefixes. This prevents the dedicated Mandarin/Cantonese rows from being reintroduced into the `other` category.

## Evidence boundary and remaining gates

- Upstream metadata confirms repository visibility, current pinned revision, dataset card license label, and config names.
- It does not constitute a per-source legal approval for this project.
- `corpus/approvals-v1.json` currently contains zero approved source entries; the 14 active source allocations remain pending approval.
- No dataset shards have been exported, no 2B-byte corpus has been assembled, and no AGI-10M full training run has occurred.
- The dataset source registry and byte mixture are a reproducible acquisition plan, not an acquired corpus.
