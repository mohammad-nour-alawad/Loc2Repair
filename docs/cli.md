# CLI Reference

Primary command:

```bash
loc2repair --help
```

## Core Workflow Commands

- `export-verified`
- `prepare`
- `run-baseline`
- `run-localized`
- `run-gold-localized`
- `run-protocol`
- `eval-protocol`
- `build-harness-predictions`
- `normalize-harness-results`
- `summarize-runs`

## Maintenance Commands (Standalone Entry Points)

- `loc2repair-summarize-runs`

## Example

```bash
loc2repair run-protocol \
  --task-file artifacts/protocol/tasks/verified_test.jsonl \
  --labels-file artifacts/protocol/labels/verified_test.jsonl \
  --dataset-root artifacts/exported_swebench_verified \
  --runs-base artifacts/runs/example_repair_model \
  --localized-arm qwen4b_loc \
  --workers 4
```

## Usage Details

- The CLI normalizes environment model variables on startup.
- For localized arms, `--localized-phase` supports `all`, `localization`, `repair`.
- Use `--resume` to continue interrupted runs.
