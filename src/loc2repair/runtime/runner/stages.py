from __future__ import annotations

import json
import os
import shlex
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from loc2repair.utils.io import write_json
from loc2repair.utils.text import safe_string_list, safe_text
from loc2repair.utils.usage import merge_usage

from .config import SandboxConfig, SandboxMounts, SandboxRunSpec
from .process_control import run_subprocess
from .sandbox import build_sandbox_mounts, map_host_path_to_container
from .usage import (
    capture_workspace_traj_state,
    parse_usage,
    persist_stage_trajectory,
    safe_float_or_zero,
    safe_usage_dict,
    usage_complete,
)
from .workspace import build_unified_diff, create_temp_root, init_workspace_git_index


def _safe_predicted_files(value: Any) -> List[str]:
    return safe_string_list(value)


def _format_cmd(template: str, mapping: Dict[str, str]) -> str:
    mapping_with_quotes = dict(mapping)
    for key, value in list(mapping.items()):
        mapping_with_quotes[f"q_{key}"] = shlex.quote(value)
    return template.format(**mapping_with_quotes)


def _load_localization_prediction(prediction_file: Path) -> List[str]:
    if prediction_file.exists():
        try:
            payload = json.loads(prediction_file.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return _safe_predicted_files(payload.get("predicted_files"))
        except json.JSONDecodeError:
            pass
    return []


def localization_stage_result_path(runs_dir: Path, instance_id: str) -> Path:
    return runs_dir / instance_id / "localization.result.json"


def load_localization_stage_result(runs_dir: Path, instance_id: str) -> Optional[Dict[str, Any]]:
    path = localization_stage_result_path(runs_dir, instance_id)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def run_localization_only(
    task: Dict[str, Any],
    *,
    task_file: Path,
    dataset_root: Path,
    runs_dir: Path,
    mode: str,
    localization_cmd_template: Optional[str],
    localization_timeout_s: int,
    resume: bool,
    resume_use_stage_cache: bool,
    workspace_root: Optional[Path],
    sandbox_config: SandboxConfig,
) -> Dict[str, Any]:
    instance_id = safe_text(task.get("instance_id"))
    if not instance_id:
        return {
            "instance_id": None,
            "mode": mode,
            "status": "error",
            "localization_status": "failed",
            "localization_error": "missing_instance_id",
            "localization_predicted_files": [],
            "localization_elapsed_sec": 0.0,
            "localization_stage_elapsed_sec": 0.0,
            "localization_usage": {},
        }

    if resume and resume_use_stage_cache:
        cached = load_localization_stage_result(runs_dir, instance_id)
        if cached is not None:
            return cached

    snapshot_rel = safe_text(task.get("snapshot_path"))
    if not snapshot_rel:
        result = {
            "instance_id": instance_id,
            "mode": mode,
            "status": "error",
            "localization_status": "failed",
            "localization_error": "missing_snapshot_path",
            "localization_predicted_files": [],
            "localization_elapsed_sec": 0.0,
            "localization_stage_elapsed_sec": 0.0,
            "localization_usage": {},
        }
        out_dir = runs_dir / instance_id
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(localization_stage_result_path(runs_dir, instance_id), result)
        return result

    source_snapshot = dataset_root / snapshot_rel
    if not source_snapshot.exists() or not source_snapshot.is_dir():
        result = {
            "instance_id": instance_id,
            "mode": mode,
            "status": "error",
            "localization_status": "failed",
            "localization_error": f"snapshot_not_found:{source_snapshot}",
            "localization_predicted_files": [],
            "localization_elapsed_sec": 0.0,
            "localization_stage_elapsed_sec": 0.0,
            "localization_usage": {},
        }
        out_dir = runs_dir / instance_id
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(localization_stage_result_path(runs_dir, instance_id), result)
        return result

    out_dir = runs_dir / instance_id
    out_dir.mkdir(parents=True, exist_ok=True)
    localization_traj = out_dir / "localization.traj.json"
    for stale_path in (
        localization_traj,
        out_dir / "localization.prediction.json",
        out_dir / "localization.prediction.json.trace.json",
        out_dir / "localization.stdout.log",
        out_dir / "localization.stderr.log",
    ):
        try:
            stale_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    started_stage = time.perf_counter()
    localization_files: List[str] = []
    localization_status = "skipped"
    localization_error: Optional[str] = None
    localization_elapsed = 0.0
    localization_usage: Dict[str, float] = {}

    temp_root = create_temp_root(
        prefix=f"locrepair_localize_{instance_id[:24]}_",
        workspace_root=workspace_root,
    )
    workspace = temp_root / "workspace"

    try:
        shutil.copytree(source_snapshot, workspace)
        init_workspace_git_index(workspace)
        localization_prediction = workspace / ".localization.prediction.json"
        localization_trace = workspace / ".localization.trace.json"

        if mode == "localized":
            if not localization_cmd_template:
                raise RuntimeError("localization mode requires --localization-cmd-template")

            sandbox_mounts: Optional[SandboxMounts] = None
            runtime_workspace = str(workspace)
            runtime_task_file = str(task_file)
            runtime_prediction = str(localization_prediction)
            runtime_trace = str(localization_trace)
            sandbox_spec: Optional[SandboxRunSpec] = None
            if sandbox_config.enabled:
                sandbox_mounts = build_sandbox_mounts(
                    config=sandbox_config,
                    workspace=workspace,
                    out_dir=out_dir,
                    task_file=task_file,
                )
                runtime_workspace = sandbox_mounts.workspace_container
                runtime_task_file = sandbox_mounts.task_file_container
                runtime_prediction = map_host_path_to_container(localization_prediction, sandbox_mounts)
                runtime_trace = map_host_path_to_container(localization_trace, sandbox_mounts)
                sandbox_spec = SandboxRunSpec(
                    config=sandbox_config,
                    mounts=sandbox_mounts,
                    instance_id=instance_id,
                    stage="localize",
                )

            base_mapping = {
                "workspace": runtime_workspace,
                "instance_id": instance_id,
                "task_file": runtime_task_file,
                "issue_title": safe_text(task.get("issue_title")),
                "issue_body": safe_text(task.get("issue_body")),
                "issue_text": safe_text(task.get("issue_text")),
                "issue_comments": safe_text(task.get("issue_comments")),
                "hints_text": safe_text(task.get("hints_text")),
                "prediction_file": runtime_prediction,
            }

            loc_cmd = _format_cmd(localization_cmd_template, base_mapping)
            loc_env = os.environ.copy()
            loc_env["LOCALIZATION_WORKSPACE"] = runtime_workspace
            loc_env["LOCALIZATION_INSTANCE_ID"] = instance_id
            loc_env["LOCALIZATION_TASK_FILE"] = runtime_task_file
            loc_env["LOCALIZATION_PREDICTION_PATH"] = runtime_prediction
            loc_env["LOCALIZATION_TRACE_PATH"] = runtime_trace
            loc_env["LOCALIZATION_ISSUE_TEXT"] = base_mapping["issue_text"]
            loc_env["LOCALIZATION_ISSUE_TITLE"] = base_mapping["issue_title"]
            loc_env["LOCALIZATION_ISSUE_BODY"] = base_mapping["issue_body"]
            loc_traj_state_before = capture_workspace_traj_state(workspace)

            loc_exit, localization_elapsed, _, _, loc_timeout_error = run_subprocess(
                cmd=loc_cmd,
                cwd=workspace,
                env=loc_env,
                timeout_s=localization_timeout_s,
                sandbox=sandbox_spec,
            )
            persist_stage_trajectory(
                before_state=loc_traj_state_before,
                workspace=workspace,
                out_path=localization_traj,
            )
            localization_usage = parse_usage(
                usage_paths=[localization_traj],
            )
            localization_files = _load_localization_prediction(localization_prediction)

            if loc_timeout_error:
                localization_status = "timeout"
                localization_error = loc_timeout_error
            elif loc_exit != 0:
                localization_status = "failed"
                localization_error = f"localization_exit_code:{loc_exit}"
            elif not localization_files:
                localization_status = "empty"
                localization_error = "localization_no_predicted_files"
            else:
                localization_status = "ok"

        stage_elapsed = time.perf_counter() - started_stage
        stage_status = "ok" if localization_status in {"ok", "skipped"} else localization_status
        result = {
            "instance_id": instance_id,
            "mode": mode,
            "status": stage_status,
            "localization_status": localization_status,
            "localization_error": localization_error,
            "localization_predicted_files": localization_files,
            "localization_elapsed_sec": round(localization_elapsed, 6),
            "localization_stage_elapsed_sec": round(stage_elapsed, 6),
            "localization_usage": localization_usage,
        }
        write_json(localization_stage_result_path(runs_dir, instance_id), result)
        return result
    except Exception as exc:  # noqa: BLE001
        stage_elapsed = time.perf_counter() - started_stage
        result = {
            "instance_id": instance_id,
            "mode": mode,
            "status": "error",
            "localization_status": "failed",
            "localization_error": f"runner_exception:{exc}",
            "localization_predicted_files": localization_files,
            "localization_elapsed_sec": round(localization_elapsed, 6),
            "localization_stage_elapsed_sec": round(stage_elapsed, 6),
            "localization_usage": localization_usage,
        }
        write_json(localization_stage_result_path(runs_dir, instance_id), result)
        return result
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def run_one(
    task: Dict[str, Any],
    *,
    task_file: Path,
    dataset_root: Path,
    runs_dir: Path,
    mode: str,
    repair_cmd_template: str,
    localization_cmd_template: Optional[str],
    timeout_s: int,
    localization_timeout_s: int,
    keep_workdir: bool,
    workspace_root: Optional[Path],
    sandbox_config: SandboxConfig,
    precomputed_localization: Optional[Dict[str, Any]] = None,
    gold_localization_files: Optional[List[str]] = None,
) -> Dict[str, Any]:
    instance_id = safe_text(task.get("instance_id"))
    if not instance_id:
        return {"instance_id": None, "status": "error", "error": "missing_instance_id"}

    snapshot_rel = safe_text(task.get("snapshot_path"))
    if not snapshot_rel:
        return {"instance_id": instance_id, "status": "error", "error": "missing_snapshot_path"}

    source_snapshot = dataset_root / snapshot_rel
    if not source_snapshot.exists() or not source_snapshot.is_dir():
        return {
            "instance_id": instance_id,
            "status": "error",
            "error": f"snapshot_not_found:{source_snapshot}",
        }

    out_dir = runs_dir / instance_id
    out_dir.mkdir(parents=True, exist_ok=True)
    localization_traj = out_dir / "localization.traj.json"
    repair_traj = out_dir / "repair.traj.json"
    result_path = out_dir / "result.json"
    stale_outputs = [
        repair_traj,
        out_dir / "localization.prediction.json",
        out_dir / "localization.prediction.json.trace.json",
        out_dir / "repair.trace.json",
        out_dir / "trace.json",
        out_dir / "localization.stdout.log",
        out_dir / "localization.stderr.log",
        out_dir / "repair.stdout.log",
        out_dir / "repair.stderr.log",
    ]
    if precomputed_localization is None:
        stale_outputs.append(localization_traj)
    for stale_path in stale_outputs:
        try:
            stale_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    temp_root = create_temp_root(
        prefix=f"locrepair_{instance_id[:24]}_",
        workspace_root=workspace_root,
    )
    workspace = temp_root / "workspace"

    started_total = time.perf_counter()

    localization_files: List[str] = []
    localization_status = "skipped"
    localization_error: Optional[str] = None
    localization_elapsed = 0.0
    localization_usage: Dict[str, float] = {}
    localization_stage_elapsed = 0.0

    repair_status = "ok"
    repair_error: Optional[str] = None
    repair_usage: Dict[str, float] = {}
    repair_elapsed = 0.0
    repair_exit_code: Optional[int] = None

    try:
        shutil.copytree(source_snapshot, workspace)
        init_workspace_git_index(workspace)

        sandbox_mounts: Optional[SandboxMounts] = None
        runtime_workspace = str(workspace)
        runtime_task_file = str(task_file)
        localization_prediction = workspace / ".localization.prediction.json"
        localization_trace = workspace / ".localization.trace.json"
        repair_trace = workspace / ".repair.trace.json"
        runtime_localization_prediction = str(localization_prediction)
        runtime_localization_trace = str(localization_trace)
        runtime_repair_trace = str(repair_trace)
        if sandbox_config.enabled:
            sandbox_mounts = build_sandbox_mounts(
                config=sandbox_config,
                workspace=workspace,
                out_dir=out_dir,
                task_file=task_file,
            )
            runtime_workspace = sandbox_mounts.workspace_container
            runtime_task_file = sandbox_mounts.task_file_container
            runtime_localization_prediction = map_host_path_to_container(localization_prediction, sandbox_mounts)
            runtime_localization_trace = map_host_path_to_container(localization_trace, sandbox_mounts)
            runtime_repair_trace = map_host_path_to_container(repair_trace, sandbox_mounts)
        base_mapping = {
            "workspace": runtime_workspace,
            "instance_id": instance_id,
            "task_file": runtime_task_file,
            "issue_title": safe_text(task.get("issue_title")),
            "issue_body": safe_text(task.get("issue_body")),
            "issue_text": safe_text(task.get("issue_text")),
            "issue_comments": safe_text(task.get("issue_comments")),
            "hints_text": safe_text(task.get("hints_text")),
            "prediction_file": runtime_localization_prediction,
        }

        if precomputed_localization is not None:
            localization_files = _safe_predicted_files(precomputed_localization.get("localization_predicted_files"))
            localization_status = safe_text(precomputed_localization.get("localization_status")) or localization_status
            localization_error = safe_text(precomputed_localization.get("localization_error")) or None
            localization_elapsed = safe_float_or_zero(precomputed_localization.get("localization_elapsed_sec"))
            localization_usage = safe_usage_dict(precomputed_localization.get("localization_usage"))
            localization_stage_elapsed = safe_float_or_zero(
                precomputed_localization.get("localization_stage_elapsed_sec")
            ) or localization_elapsed
        elif mode == "localized":
            if not localization_cmd_template:
                raise RuntimeError("localization mode requires --localization-cmd-template")

            loc_cmd = _format_cmd(localization_cmd_template, base_mapping)
            loc_env = os.environ.copy()
            loc_env["LOCALIZATION_WORKSPACE"] = runtime_workspace
            loc_env["LOCALIZATION_INSTANCE_ID"] = instance_id
            loc_env["LOCALIZATION_TASK_FILE"] = runtime_task_file
            loc_env["LOCALIZATION_PREDICTION_PATH"] = runtime_localization_prediction
            loc_env["LOCALIZATION_TRACE_PATH"] = runtime_localization_trace
            loc_env["LOCALIZATION_ISSUE_TEXT"] = base_mapping["issue_text"]
            loc_env["LOCALIZATION_ISSUE_TITLE"] = base_mapping["issue_title"]
            loc_env["LOCALIZATION_ISSUE_BODY"] = base_mapping["issue_body"]
            loc_traj_state_before = capture_workspace_traj_state(workspace)
            loc_sandbox_spec = (
                SandboxRunSpec(
                    config=sandbox_config,
                    mounts=sandbox_mounts,
                    instance_id=instance_id,
                    stage="localize",
                )
                if sandbox_config.enabled and sandbox_mounts is not None
                else None
            )

            loc_exit, localization_elapsed, _, _, loc_timeout_error = run_subprocess(
                cmd=loc_cmd,
                cwd=workspace,
                env=loc_env,
                timeout_s=localization_timeout_s,
                sandbox=loc_sandbox_spec,
            )
            persist_stage_trajectory(
                before_state=loc_traj_state_before,
                workspace=workspace,
                out_path=localization_traj,
            )
            localization_usage = parse_usage(
                usage_paths=[localization_traj],
            )
            localization_files = _load_localization_prediction(localization_prediction)

            if loc_timeout_error:
                localization_status = "timeout"
                localization_error = loc_timeout_error
            elif loc_exit != 0:
                localization_status = "failed"
                localization_error = f"localization_exit_code:{loc_exit}"
            elif not localization_files:
                localization_status = "empty"
                localization_error = "localization_no_predicted_files"
            else:
                localization_status = "ok"
            localization_stage_elapsed = localization_elapsed
        elif mode == "gold_localized":
            localization_files = _safe_predicted_files(gold_localization_files)
            if localization_files:
                localization_status = "ok"
            else:
                localization_status = "empty"
                localization_error = "missing_gold_localization_files"
            localization_elapsed = 0.0
            localization_stage_elapsed = 0.0

        localization_files_json = json.dumps(localization_files, ensure_ascii=True)
        localization_files_csv = ",".join(localization_files)
        localization_bullets = "\n".join(f"- {path}" for path in localization_files)
        repair_prompt = base_mapping["issue_text"]
        if base_mapping["hints_text"]:
            repair_prompt = (
                f"{repair_prompt}\n\n"
                "Dataset hints:\n"
                f"{base_mapping['hints_text']}"
            ).strip()
        if mode in {"localized", "gold_localized"} and localization_files:
            repair_prompt = (
                f"{repair_prompt}\n\n"
                "Target files (high-confidence), prioritize these files first:\n"
                f"{localization_bullets}"
            ).strip()

        repair_mapping = dict(base_mapping)
        repair_mapping["localization_files_json"] = localization_files_json
        repair_mapping["localization_files_csv"] = localization_files_csv
        repair_mapping["localization_bullets"] = localization_bullets
        repair_mapping["repair_prompt"] = repair_prompt

        repair_cmd = _format_cmd(repair_cmd_template, repair_mapping)
        repair_env = os.environ.copy()
        repair_env["SWEBENCH_WORKSPACE"] = str(workspace)
        repair_env["SWEBENCH_INSTANCE_ID"] = instance_id
        repair_env["SWEBENCH_TASK_FILE"] = str(task_file)
        repair_env["SWEBENCH_ISSUE_TEXT"] = repair_mapping["issue_text"]
        repair_env["SWEBENCH_ISSUE_TITLE"] = repair_mapping["issue_title"]
        repair_env["SWEBENCH_ISSUE_BODY"] = repair_mapping["issue_body"]
        repair_env["SWEBENCH_TRACE_PATH"] = str(repair_trace)
        repair_env["LOC_REPAIR_LOCALIZATION_FILES_JSON"] = localization_files_json
        repair_env["LOC_REPAIR_LOCALIZATION_FILES_CSV"] = localization_files_csv
        repair_env["LOC_REPAIR_MODE"] = mode

        repair_env["SWEBENCH_WORKSPACE"] = runtime_workspace
        repair_env["SWEBENCH_TASK_FILE"] = runtime_task_file
        repair_env["SWEBENCH_TRACE_PATH"] = runtime_repair_trace

        repair_sandbox_spec = (
            SandboxRunSpec(
                config=sandbox_config,
                mounts=sandbox_mounts,
                instance_id=instance_id,
                stage="repair",
            )
            if sandbox_config.enabled and sandbox_mounts is not None
            else None
        )
        repair_traj_state_before = capture_workspace_traj_state(workspace)
        repair_exit, repair_elapsed, _, _, rep_timeout_error = run_subprocess(
            cmd=repair_cmd,
            cwd=workspace,
            env=repair_env,
            timeout_s=timeout_s,
            sandbox=repair_sandbox_spec,
        )
        persist_stage_trajectory(
            before_state=repair_traj_state_before,
            workspace=workspace,
            out_path=repair_traj,
        )
        repair_exit_code = repair_exit
        repair_usage = parse_usage(
            usage_paths=[repair_traj],
        )

        if rep_timeout_error:
            repair_status = "timeout"
            repair_error = rep_timeout_error
        elif repair_exit != 0:
            repair_status = "agent_failed"
            repair_error = f"repair_exit_code:{repair_exit}"

        predicted_diff, changed_files = build_unified_diff(workspace)
        total_elapsed = time.perf_counter() - started_total
        if precomputed_localization is not None:
            total_elapsed += max(0.0, localization_stage_elapsed)
        total_usage = merge_usage(localization_usage, repair_usage)
        localization_usage_complete = (
            localization_status == "skipped" or usage_complete(localization_usage, require_cost=False)
        )
        repair_usage_complete = usage_complete(repair_usage, require_cost=False)
        usage_complete_flag = usage_complete(total_usage, require_cost=False)

        result = {
            "instance_id": instance_id,
            "mode": mode,
            "status": "ok" if repair_status == "ok" else repair_status,
            "error": repair_error,
            "localization_status": localization_status,
            "localization_error": localization_error,
            "localization_predicted_files": localization_files,
            "localization_elapsed_sec": round(localization_elapsed, 6),
            "repair_elapsed_sec": round(repair_elapsed, 6),
            "elapsed_sec": round(total_elapsed, 6),
            "repair_exit_code": repair_exit_code,
            "predicted_diff": predicted_diff,
            "changed_files": changed_files,
            "localization_usage": localization_usage,
            "repair_usage": repair_usage,
            "usage": total_usage,
            "localization_usage_complete": localization_usage_complete,
            "repair_usage_complete": repair_usage_complete,
            "usage_complete": usage_complete_flag,
        }
        write_json(result_path, result)
        return result

    except Exception as exc:  # noqa: BLE001
        total_elapsed = time.perf_counter() - started_total
        if precomputed_localization is not None:
            total_elapsed += max(0.0, localization_stage_elapsed)
        total_usage = merge_usage(localization_usage, repair_usage)
        localization_usage_complete = (
            localization_status == "skipped" or usage_complete(localization_usage, require_cost=False)
        )
        repair_usage_complete = usage_complete(repair_usage, require_cost=False)
        usage_complete_flag = usage_complete(total_usage, require_cost=False)
        result = {
            "instance_id": instance_id,
            "mode": mode,
            "status": "error",
            "error": f"runner_exception:{exc}",
            "localization_status": localization_status,
            "localization_error": localization_error,
            "localization_predicted_files": localization_files,
            "predicted_diff": "",
            "changed_files": [],
            "localization_elapsed_sec": round(localization_elapsed, 6),
            "repair_elapsed_sec": round(repair_elapsed, 6),
            "elapsed_sec": round(total_elapsed, 6),
            "localization_usage": localization_usage,
            "repair_usage": repair_usage,
            "usage": total_usage,
            "localization_usage_complete": localization_usage_complete,
            "repair_usage_complete": repair_usage_complete,
            "usage_complete": usage_complete_flag,
        }
        write_json(result_path, result)
        return result
    finally:
        if not keep_workdir:
            shutil.rmtree(temp_root, ignore_errors=True)
