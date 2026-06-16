from __future__ import annotations

from pathlib import Path

THIS_FILE = Path(__file__).resolve()
SRC_ROOT = THIS_FILE.parents[2]
REPO_ROOT = THIS_FILE.parents[3]

EXPORT_MODULE = "loc2repair.dataset.swebench_export"
PREPARE_MODULE = "loc2repair.dataset.protocol_prepare"
RUN_AGENT_MODULE = "loc2repair.runtime.agent_runner"
EVALUATE_MODULE = "loc2repair.evaluation.protocol_eval"
HARNESS_TOOLS_MODULE = "loc2repair.evaluation.harness_io"
SUMMARIZE_RUNS_MODULE = "loc2repair.tools.summarize_runs"

DEFAULT_LOCALIZATION_CONFIG_PATH = REPO_ROOT / "configs" / "localization.yaml"
DEFAULT_LOCALIZATION_ADAPTER_PATH = SRC_ROOT / "loc2repair" / "localization" / "runner_entry.py"

DEFAULT_REPAIR_CMD = (
    'cd "{workspace}" && '
    'OPENAI_BASE_URL="${{REPAIR_BASE_URL:-${{OPENAI_BASE_URL:-$LLM_BASE_URL}}}}" '
    'OPENAI_API_KEY="${{REPAIR_API_KEY:-${{OPENAI_API_KEY:-$LLM_API_KEY}}}}" '
    'mini --exit-immediately -y '
    '-t {q_repair_prompt} '
    '-m "$REPAIR_MODEL"'
)

DEFAULT_LOCALIZATION_CMD = (
    'cd "{workspace}" && '
    'OPENAI_BASE_URL="${{LOCALIZATION_BASE_URL:-$OPENAI_BASE_URL}}" '
    'OPENAI_API_KEY="${{LOCALIZATION_API_KEY:-$OPENAI_API_KEY}}" '
    f'python3 "{DEFAULT_LOCALIZATION_ADAPTER_PATH.as_posix()}" '
    '--task-file "$LOCALIZATION_TASK_FILE" '
    '--instance-id "$LOCALIZATION_INSTANCE_ID" '
    '--workspace "$LOCALIZATION_WORKSPACE" '
    '--trace-file "{prediction_file}.trace.json" '
    '--prediction-file "$LOCALIZATION_PREDICTION_PATH" '
    '--issue-mode title_body_comments '
    f'--mini-config-path "{DEFAULT_LOCALIZATION_CONFIG_PATH.as_posix()}" '
    '--mini-cmd-template \'cd "{{workspace}}" && mini --exit-immediately -y -c {{q_mini_config_path}} -t {{q_agent_prompt}} -m "$LOCALIZATION_MODEL"\''
)

DEFAULT_EXPORT_ROOT = "artifacts/exported_swebench_verified"
DEFAULT_PROTOCOL_ROOT = "artifacts/protocol"
DEFAULT_RUNS_ROOT = "artifacts/runs"
DEFAULT_REPAIR_RUN_ROOT = f"{DEFAULT_RUNS_ROOT}/manual"
DEFAULT_LOCALIZED_ARM = "qwen4b_loc"
