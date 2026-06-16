# Architecture

## System Purpose

Loc2Repair evaluates repair quality/efficiency under multiple execution arms:

- `baseline`: repair directly from issue context
- `localized`: localize files, then repair
- `gold_localized`: bypass localization with gold labels

## High-Level Data Flow

1. `dataset/swebench_export.py` exports SWE-bench Verified instances into local per-PR folders.
2. `dataset/protocol_prepare.py` converts exports into protocol `tasks/*.jsonl` and `labels/*.jsonl`.
3. `runtime/agent_runner.py` executes arms per instance and writes run artifacts (`result.json`, traces, logs).
4. `evaluation/harness_io.py` converts run outputs to/from SWE-bench harness formats.
5. `evaluation/protocol_eval.py` computes per-arm summaries and paired deltas.

## Package Boundaries

- `loc2repair.cli`: orchestration and command routing
- `loc2repair.dataset`: dataset export and protocol preparation
- `loc2repair.runtime`: subprocess/sandbox execution of localization and repair stages
- `loc2repair.localization`: localization adapter around mini-swe-agent
- `loc2repair.evaluation`: metrics and harness interoperability
- `loc2repair.tools`: reporting helpers for generated runs
- `loc2repair.utils`: narrow shared utilities (`io`, `text`, `usage`)

## Configuration Boundaries

- Environment config: `.env` (model/provider/API/sandbox controls)
- YAML prompts/config:
  - `configs/localization.yaml`
  - `configs/repair.yaml`

## Runtime Isolation

`runtime/agent_runner.py` supports optional per-instance docker sandboxing (`LOC_REPAIR_SANDBOX_*`), including:

- network policy
- read-only root filesystem
- capability drops
- resource limits
- optional host path mapping for docker-outside-of-docker setups

## Stable vs Experimental Surfaces

- Stable: `src/loc2repair`, `configs`, root CLI.
- Experiment-specific: `experiments/` runbooks.
