# Configuration

## Environment Variables

Configuration is loaded from `.env` (see `.env.example`).

### Model and Provider

- `LLM_PROVIDER`
- `LLM_BASE_URL`
- `LLM_MODEL`
- `LLM_API_KEY`
- `MSWEA_MODEL_PROVIDER`
- `MSWEA_MODEL_NAME`
- `LOCALIZATION_MODEL`
- `REPAIR_MODEL`

### Stage-Specific Endpoints

- `LOCALIZATION_BASE_URL`
- `LOCALIZATION_API_KEY`
- `REPAIR_BASE_URL`
- `REPAIR_API_KEY`

### Export

- `github_token` (required for GitHub API calls during export)

### Sandbox Controls

- `LOC_REPAIR_SANDBOX_MODE` (`off` or `docker`)
- `LOC_REPAIR_SANDBOX_IMAGE`
- `LOC_REPAIR_SANDBOX_NETWORK`
- `LOC_REPAIR_SANDBOX_CPUS`
- `LOC_REPAIR_SANDBOX_MEMORY`
- `LOC_REPAIR_SANDBOX_PIDS_LIMIT`
- `LOC_REPAIR_SANDBOX_READ_ONLY_ROOT`
- `LOC_REPAIR_SANDBOX_HOST_PATH_MAP`
- `LOC_REPAIR_SANDBOX_EXTRA_ENV`
- `LOC_REPAIR_WORKSPACE_ROOT`

## YAML Configs

- `configs/localization.yaml`
- `configs/repair.yaml`

The localization adapter uses `configs/localization.yaml` by default.

## Path Conventions

- Generated data and outputs should live under `artifacts/`.
- Stable source code must remain under `src/loc2repair/`.
