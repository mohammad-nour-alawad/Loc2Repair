# Experiment: Gemma-4-26B-A4B-it Baseline vs Qwen3-4B Localization + Gemma-4-26B-A4B-it Repair

This experiment tests whether a cheaper localization model can reduce end-to-end cost/time while keeping repair power close.

## Hypothesis

- Baseline arm: strong model does repair directly (`gemma-4-26B-A4B-it`).
- Two-stage arm: cheap localization (`Qwen3-4B-Instruct-2507` or `gemma-4E4B-it`) + strong repair (`gemma-4-26B-A4B-it`).
- Expected: similar resolved rate, lower average tokens/cost, and often better wall-clock.

## 0) One-time dataset prep

```bash
loc2repair export-verified \
  --split test \
  --out-root artifacts/exported_swebench_verified

loc2repair prepare \
  --dataset-root artifacts/exported_swebench_verified \
  --out-root artifacts/protocol \
  --split-name verified_test
```

## 1) Env setup for split endpoints/keys

Add these at the end of `.env`:

```bash
LOCALIZATION_BASE_URL="http://<localization_endpoint>/v1"
LOCALIZATION_API_KEY="<localization_api_key>"
REPAIR_BASE_URL="http://<repair_endpoint>/v1"
REPAIR_API_KEY="<repair_api_key>"
LOCALIZATION_MODEL="Qwen3-4B-Instruct-2507"
# For alternative localizer experiments: LOCALIZATION_MODEL="gemma-4E4B-it"
REPAIR_MODEL="gemma-4-26B-A4B-it"

# Hardened per-instance sandbox
LOC_REPAIR_SANDBOX_MODE=docker
LOC_REPAIR_SANDBOX_IMAGE="loc2repair-sandbox:latest"
LOC_REPAIR_SANDBOX_NETWORK="host"
LOC_REPAIR_SANDBOX_CPUS="2"
LOC_REPAIR_SANDBOX_MEMORY="4g"
LOC_REPAIR_SANDBOX_PIDS_LIMIT="512"
LOC_REPAIR_SANDBOX_READ_ONLY_ROOT="1"
LOC_REPAIR_WORKSPACE_ROOT="artifacts/tmp_workspaces"
LOC_REPAIR_SANDBOX_HOST_PATH_MAP="/workspaces/loc2repair=<host_repo_path>"
LOC_REPAIR_SANDBOX_EXTRA_ENV=""
```

Build the dedicated sandbox image once:

```bash
bash ./scripts/build_sandbox_image.sh \
  loc2repair-sandbox:latest
```

## 2) Run each arm separately

Assumes model selection is set in your runtime environment (for example via the `.env` lines above).

Use one localization preset before running commands:

```bash
# Preset A (default): Qwen3-4B localizer
export LOCALIZATION_MODEL="Qwen3-4B-Instruct-2507"
export RUNS_BASE="artifacts/runs/gemma4_26b_a4b_it"
export LOCALIZED_ARM="qwen4b_loc"
export RUN_ID_PREFIX="gemma4-26b-a4b-it-vs-qwen4b-loc"

# Preset B: Gemma4E4B localizer
# export LOCALIZATION_MODEL="gemma-4E4B-it"
# export LOCALIZED_ARM="gemma4e4b_loc"
# export RUN_ID_PREFIX="gemma4-26b-a4b-it-vs-gemma4e4b-loc"
```

### Baseline

```bash
loc2repair run-baseline \
  --task-file artifacts/protocol/tasks/verified_test.jsonl \
  --dataset-root artifacts/exported_swebench_verified \
  --runs-dir $RUNS_BASE/baseline \
  --out $RUNS_BASE/baseline/baseline.jsonl \
  --workers 20 --resume
```

### Localized

```bash
# Phase 1: localization only
loc2repair run-localized \
  --task-file artifacts/protocol/tasks/verified_test.jsonl \
  --dataset-root artifacts/exported_swebench_verified \
  --runs-dir $RUNS_BASE/$LOCALIZED_ARM \
  --out $RUNS_BASE/$LOCALIZED_ARM/localized.jsonl \
  --workers 20 --localized-phase localization --resume

# Phase 2: repair only (consumes cached phase-1 localization outputs)
loc2repair run-localized \
  --task-file artifacts/protocol/tasks/verified_test.jsonl \
  --dataset-root artifacts/exported_swebench_verified \
  --runs-dir $RUNS_BASE/$LOCALIZED_ARM \
  --out $RUNS_BASE/$LOCALIZED_ARM/localized.jsonl \
  --workers 20 --localized-phase repair --resume
```

### Gold Localized

```bash
loc2repair run-gold-localized \
  --task-file artifacts/protocol/tasks/verified_test.jsonl \
  --labels-file artifacts/protocol/labels/verified_test.jsonl \
  --dataset-root artifacts/exported_swebench_verified \
  --runs-dir $RUNS_BASE/gold_localized \
  --out $RUNS_BASE/gold_localized/gold_localized.jsonl \
  --workers 20 --resume
```

## 3) Build SWE-bench harness predictions

```bash
loc2repair build-harness-predictions \
  --runs-dir $RUNS_BASE/baseline \
  --out $RUNS_BASE/baseline/baseline.swebench_predictions.jsonl \
  --model-name-or-path 'gemma-4-26B-A4B-it'

loc2repair build-harness-predictions \
  --runs-dir $RUNS_BASE/$LOCALIZED_ARM \
  --out $RUNS_BASE/$LOCALIZED_ARM/localized.swebench_predictions.jsonl \
  --model-name-or-path 'gemma-4-26B-A4B-it'

loc2repair build-harness-predictions \
  --runs-dir $RUNS_BASE/gold_localized \
  --out $RUNS_BASE/gold_localized/gold_localized.swebench_predictions.jsonl \
  --model-name-or-path 'gemma-4-26B-A4B-it'
```

## 4) Run SWE-bench harness

```bash
python3 -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Verified \
  --split test \
  --predictions_path $RUNS_BASE/baseline/baseline.swebench_predictions.jsonl \
  --max_workers 20 \
  --run_id ${RUN_ID_PREFIX}-baseline

python3 -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Verified \
  --split test \
  --predictions_path $RUNS_BASE/$LOCALIZED_ARM/localized.swebench_predictions.jsonl \
  --max_workers 20 \
  --run_id ${RUN_ID_PREFIX}-localized

python3 -m swebench.harness.run_evaluation \
  --dataset_name princeton-nlp/SWE-bench_Verified \
  --split test \
  --predictions_path $RUNS_BASE/gold_localized/gold_localized.swebench_predictions.jsonl \
  --max_workers 20 \
  --run_id ${RUN_ID_PREFIX}-gold-localized
```

## 5) Normalize harness outputs (no placeholders)

```bash
BASELINE_HARNESS_JSON="$(find . -maxdepth 5 -type f -name '*${RUN_ID_PREFIX}-baseline*.json' | head -n 1)"
LOCALIZED_HARNESS_JSON="$(find . -maxdepth 5 -type f -name '*${RUN_ID_PREFIX}-localized*.json' | head -n 1)"
GOLD_LOCALIZED_HARNESS_JSON="$(find . -maxdepth 5 -type f -name '*${RUN_ID_PREFIX}-gold-localized*.json' | head -n 1)"

mv "$BASELINE_HARNESS_JSON" "$RUNS_BASE/baseline/swebench.harness.raw.json"
mv "$LOCALIZED_HARNESS_JSON" "$RUNS_BASE/$LOCALIZED_ARM/swebench.harness.raw.json"
mv "$GOLD_LOCALIZED_HARNESS_JSON" "$RUNS_BASE/gold_localized/swebench.harness.raw.json"

loc2repair normalize-harness-results \
  --in "$RUNS_BASE/baseline/swebench.harness.raw.json" \
  --out "$RUNS_BASE/baseline/baseline.harness.eval.jsonl" \
  --all-instance-ids-from artifacts/protocol/labels/verified_test.jsonl

loc2repair normalize-harness-results \
  --in "$RUNS_BASE/$LOCALIZED_ARM/swebench.harness.raw.json" \
  --out "$RUNS_BASE/$LOCALIZED_ARM/localized.harness.eval.jsonl" \
  --all-instance-ids-from artifacts/protocol/labels/verified_test.jsonl

loc2repair normalize-harness-results \
  --in "$RUNS_BASE/gold_localized/swebench.harness.raw.json" \
  --out "$RUNS_BASE/gold_localized/gold_localized.harness.eval.jsonl" \
  --all-instance-ids-from artifacts/protocol/labels/verified_test.jsonl
```

## 6) Evaluate paired deltas (resolved, time, tokens, cost)

```bash
loc2repair eval-protocol \
  --labels artifacts/protocol/labels/verified_test.jsonl \
  --repair-runs-dir "$RUNS_BASE" \
  --out "$RUNS_BASE/eval.summary.json"

cat "$RUNS_BASE/eval.summary.json"
```

## Optional: small pilot run

Add a small `--limit` value to the run step when validating the environment before a full benchmark run.

## Optional: clean up unresolved eval containers

```bash
docker ps -aq --filter "name=sweb.eval." | xargs -r docker rm -f
```
