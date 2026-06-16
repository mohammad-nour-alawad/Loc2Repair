# Experiments

`experiments/` contains runbooks for specific model pairings and evaluation setups.

Current examples:

- `experiments/EXPERIMENT_GEMMA4_26B_A4B_IT_WITH_GOLD_LOCALIZED.md`
- `experiments/EXPERIMENT_GLM47_FLASH_WITH_GOLD_LOCALIZED.md`
- `experiments/EXPERIMENT_QWEN35_35B_A3B_WITH_GOLD_LOCALIZED.md`

## Intended Use

- Reproducible benchmark campaigns.
- Cost/quality comparisons between localization + repair model combinations.
- Harness/evaluation command templates tied to named runs.

## Non-Goals

- These documents are not the canonical architecture docs.
- They are command templates for reproducing named runs and use placeholders for local endpoints, paths, and credentials.

For core day-to-day usage, start from:

- `README.md`
- `docs/cli.md`
- `docs/configuration.md`
