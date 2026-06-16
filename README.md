# Loc2Repair

Loc2Repair is a benchmark pipeline for evaluating whether localization improves automated code repair on SWE-bench Verified style tasks.

The Loc2Repair paper has been accepted to the Generative Code Intelligence Workshop (GeCoIn 2026), co-located with IJCAI-ECAI 2026.

Authors: **Mohammad Nour Al Awad** and **Sergey Ivanov**, ITMO University.

The full artifact bundle is published with this repository's `v1.0.0` release.

It supports:

- baseline repair (`baseline`)
- localization then repair (`localized`)
- gold localization then repair (`gold_localized`)

## Why This Repo Exists

The project is built to answer practical questions:

- Does adding a localization stage improve resolved rate?
- Does it reduce time, tokens, and cost?
- Which model combinations are best for quality vs efficiency?

## Repository Layout

```text
.
├── src/loc2repair/          # Python package source code
│   ├── cli/                 # Main CLI orchestration
│   ├── dataset/             # SWE-bench export + protocol prep
│   ├── runtime/             # Per-instance agent execution
│   ├── evaluation/          # Metrics + harness I/O helpers
│   ├── localization/        # Localization adapter/runtime
│   ├── tools/               # Ops utilities for run maintenance
│   └── utils/               # Shared focused utilities
├── configs/                 # Runtime YAML configs
├── experiments/             # Experiment playbooks
├── docker/                  # Docker definitions
├── scripts/                 # Small shell helpers
├── docs/                    # Architecture and contributor docs
└── artifacts/               # Selected generated outputs
    ├── protocol/            # Prepared task/label files
    ├── runs/                # Compact run outputs: <repair_model>/<arm_run>/
    │                         # arm_run is baseline, qwen4b_loc, gemma4e4b_loc, or gold_localized
    └── paper/               # Paper artifact generators and generated out/ tables/plots
```

## Artifacts Storage

The repository keeps a compact in-tree artifact subset for quick inspection and reproducing the reported aggregate metrics. Full artifacts are published with this repository's `v1.0.0` release. The release bundle includes complete model outputs, operation logs, command trajectories, and per-instance test commands and results for each protocol arm and repair backbone.

The in-tree artifact subset is:

- `artifacts/paper/**`: paper-facing artifact scripts plus generated outputs under `artifacts/paper/out/`
- `artifacts/protocol/**`
- compact run summaries under `artifacts/runs/**/eval.summary*.json`

Paper outputs are documented in `artifacts/paper/README.md`. The current generated files are:

- `artifacts/paper/out/PAPER_TABLES.md`
- `artifacts/paper/out/comparison_dashboard.png`
- `artifacts/paper/out/effectiveness_efficiency_tradeoff.png`

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .[dev]
cp .env.example .env
```

Then set real values in `.env` (at minimum `github_token`, API endpoints/keys, and model names).

## Stable Workflow

1. Export dataset

```bash
loc2repair export-verified --split test --out-root artifacts/exported_swebench_verified
```

2. Prepare protocol task/label files

```bash
loc2repair prepare \
  --dataset-root artifacts/exported_swebench_verified \
  --out-root artifacts/protocol \
  --split-name verified_test
```

3. Run protocol arms

```bash
loc2repair run-protocol \
  --task-file artifacts/protocol/tasks/verified_test.jsonl \
  --labels-file artifacts/protocol/labels/verified_test.jsonl \
  --dataset-root artifacts/exported_swebench_verified \
  --runs-base artifacts/runs/example_repair_model \
  --localized-arm qwen4b_loc \
  --workers 4
```

4. Build harness predictions (per arm)

```bash
loc2repair build-harness-predictions \
  --runs-dir artifacts/runs/example_repair_model/baseline \
  --out artifacts/runs/example_repair_model/baseline/baseline.swebench_predictions.jsonl
```

5. Evaluate protocol deltas

```bash
loc2repair eval-protocol \
  --labels artifacts/protocol/labels/verified_test.jsonl \
  --repair-runs-dir artifacts/runs/example_repair_model \
  --out artifacts/runs/example_repair_model/eval.summary.json
```

## CLI

```bash
loc2repair --help
```

Maintenance commands are available directly from `loc2repair`:

- `summarize-runs`

Standalone entry points are also installed:

- `loc2repair-summarize-runs`

## Documentation

- `docs/architecture.md`
- `docs/development.md`
- `docs/cli.md`
- `docs/configuration.md`
- `docs/experiments.md`

## Research vs Production

- Stable workflows: `src/loc2repair/*`, `configs/*`, CLI commands above.
- Experiment runbooks: `experiments/*`.

## Docker

The backbone compose files provide local OpenAI-compatible vLLM endpoints for the models used in the experiments:

- `docker/backbones/localization.compose.yml` starts the localization backbones (`Qwen3-4B` on port `5118` and `gemma-4-E4B-it` on port `5121`).
- `docker/backbones/repair.compose.yml` starts the repair backbones (`GLM-4.7-Flash` on port `5117`, `Qwen3.5-35B-A3B` on port `5120`, and `gemma-4-26B-A4B-it` on port `5119`).

They configure the vLLM images, GPU reservations, model-specific tool-call parsers, served model names, ports, and shared Hugging Face/template cache mounts used by the experiment runbooks.

```bash
docker compose -f docker/backbones/localization.compose.yml up -d
docker compose -f docker/backbones/repair.compose.yml up -d
```

Build the sandbox image used by runtime isolation:

```bash
bash ./scripts/build_sandbox_image.sh loc2repair-sandbox:latest
```

## Citation

```bibtex
@inproceedings{alawad2026loc2repair,
  title     = {Loc2Repair: A Framework for Evaluating the Impact of File-Level Issue Localization in Repo-Level LLM Repair},
  author    = {Al Awad, Mohammad Nour and Ivanov, Sergey},
  booktitle = {Proceedings of the Generative Code Intelligence Workshop (GeCoIn 2026), co-located with IJCAI-ECAI 2026},
  series    = {CEUR Workshop Proceedings},
  year      = {2026},
  note      = {To appear}
}
```
