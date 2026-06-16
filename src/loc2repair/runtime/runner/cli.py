from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path
from typing import Any, Dict, List

from loc2repair.utils.io import read_jsonl, write_json
from loc2repair.utils.text import safe_text

from .config import (
    DEFAULT_CONTAINER_OUT,
    DEFAULT_CONTAINER_TASK_FILE,
    DEFAULT_CONTAINER_WORKSPACE,
    build_sandbox_config,
    env_flag,
)
from .execution import execute_tasks, load_completed, load_gold_files_by_instance, read_jsonl_best_effort
from .process_control import kill_all_active_process_groups
from .stages import (
    load_localization_stage_result,
    localization_stage_result_path,
    run_localization_only,
    run_one,
)
from .usage import backfill_result_usage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repair agent with optional localization stage")
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["baseline", "localized", "gold_localized"],
        default="baseline",
    )
    parser.add_argument("--labels-file", type=Path, default=None)
    parser.add_argument("--repair-cmd-template", required=True)
    parser.add_argument("--localization-cmd-template", default=None)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--localization-timeout", type=int, default=90)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--localized-two-phase", action="store_true")
    parser.add_argument(
        "--localized-phase",
        choices=["all", "localization", "repair"],
        default="all",
        help=(
            "For localized modes: run both stages (all), only localization, "
            "or only repair using cached localization stage outputs."
        ),
    )
    parser.add_argument("--keep-workdir", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(safe_text(os.environ.get("LOC_REPAIR_WORKSPACE_ROOT")))
        if safe_text(os.environ.get("LOC_REPAIR_WORKSPACE_ROOT"))
        else None,
        help="Optional root dir for temp per-instance workspaces (recommended for docker-outside-of-docker).",
    )
    parser.add_argument(
        "--sandbox-mode",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_MODE")) or "off",
        choices=["off", "docker"],
        help="Execution sandbox for per-instance stages.",
    )
    parser.add_argument(
        "--sandbox-image",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_IMAGE")),
        help="Container image used when --sandbox-mode=docker.",
    )
    parser.add_argument(
        "--sandbox-network",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_NETWORK")) or "none",
        help="Docker network mode for sandboxed runs (default: none).",
    )
    parser.add_argument(
        "--sandbox-cpus",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_CPUS")) or "2",
        help="Optional docker --cpus value.",
    )
    parser.add_argument(
        "--sandbox-memory",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_MEMORY")) or "4g",
        help="Optional docker --memory value.",
    )
    parser.add_argument(
        "--sandbox-pids-limit",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_PIDS_LIMIT")) or "512",
        help="Optional docker --pids-limit value.",
    )
    parser.add_argument(
        "--sandbox-user",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_USER")),
        help="Optional docker --user value, default is current uid:gid.",
    )
    parser.add_argument(
        "--sandbox-read-only-root",
        action=argparse.BooleanOptionalAction,
        default=env_flag("LOC_REPAIR_SANDBOX_READ_ONLY_ROOT", True),
        help="Use read-only root filesystem in sandbox containers.",
    )
    parser.add_argument(
        "--sandbox-container-workspace",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_CONTAINER_WORKSPACE")) or DEFAULT_CONTAINER_WORKSPACE,
        help="Container path for mounted workspace.",
    )
    parser.add_argument(
        "--sandbox-container-out",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_CONTAINER_OUT")) or DEFAULT_CONTAINER_OUT,
        help="Container path for mounted output directory.",
    )
    parser.add_argument(
        "--sandbox-container-task-file",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_CONTAINER_TASK_FILE")) or DEFAULT_CONTAINER_TASK_FILE,
        help="Container path for mounted protocol task file.",
    )
    parser.add_argument(
        "--sandbox-host-path-map",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_HOST_PATH_MAP")),
        help=(
            "Optional comma-separated local_to_host path mappings for docker-outside-of-docker, "
            "e.g. /workspace/project=/host/path/to/project"
        ),
    )
    parser.add_argument(
        "--sandbox-extra-env",
        default=safe_text(os.environ.get("LOC_REPAIR_SANDBOX_EXTRA_ENV")),
        help="Comma-separated additional env names to pass into sandbox containers.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.localized_phase != "all" and args.mode != "localized":
        raise ValueError("--localized-phase is only valid for --mode localized")
    localization_only = args.mode == "localized" and args.localized_phase == "localization"
    repair_only = args.mode == "localized" and args.localized_phase == "repair"

    args.task_file = args.task_file.resolve()
    args.dataset_root = args.dataset_root.resolve()
    args.runs_dir = args.runs_dir.resolve()
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    if args.workspace_root is not None:
        args.workspace_root = args.workspace_root.resolve()
    if safe_text(args.sandbox_host_path_map):
        os.environ["LOC_REPAIR_SANDBOX_HOST_PATH_MAP"] = safe_text(args.sandbox_host_path_map)
    if safe_text(args.sandbox_extra_env):
        os.environ["LOC_REPAIR_SANDBOX_EXTRA_ENV"] = safe_text(args.sandbox_extra_env)

    sandbox_config = build_sandbox_config(args)
    if sandbox_config.enabled and args.workspace_root is None:
        # docker-outside-of-docker cannot bind mount container-internal /tmp paths.
        args.workspace_root = args.runs_dir / ".sandbox_workspaces"
    if sandbox_config.enabled:
        print(
            f"[sandbox] mode=docker image={sandbox_config.image} "
            f"network={sandbox_config.network} read_only_root={sandbox_config.read_only_root} "
            f"host_path_map_rules={len(sandbox_config.host_path_map)}"
        )

    tasks = read_jsonl(args.task_file)
    if args.limit is not None and args.limit > 0:
        tasks = tasks[: args.limit]

    gold_files_by_instance: Dict[str, List[str]] = {}
    if args.mode == "gold_localized":
        if args.labels_file is None:
            raise ValueError("--mode gold_localized requires --labels-file")
        args.labels_file = args.labels_file.resolve()
        if not args.labels_file.exists():
            raise FileNotFoundError(f"labels file not found: {args.labels_file}")
        gold_files_by_instance = load_gold_files_by_instance(args.labels_file)

    write_mode = "w"
    completed: set[str] = set()
    resume_requires_jsonl_membership = args.resume and args.out is not None
    resume_use_localization_stage_cache = args.resume and not resume_requires_jsonl_membership
    if args.resume and args.out and args.out.exists():
        completed = load_completed(read_jsonl_best_effort(args.out))
        if completed and not localization_only:
            write_mode = "a"

    if args.resume:
        filtered: List[Dict[str, Any]] = []
        usage_backfilled = 0
        if localization_only:
            for task in tasks:
                iid = safe_text(task.get("instance_id"))
                if not iid:
                    continue
                if resume_requires_jsonl_membership:
                    if iid in completed:
                        continue
                else:
                    if localization_stage_result_path(args.runs_dir, iid).exists():
                        continue
                filtered.append(task)
            tasks = filtered
        else:
            for task in tasks:
                iid = safe_text(task.get("instance_id"))
                if not iid:
                    continue
                if iid in completed:
                    result_path = args.runs_dir / iid / "result.json"
                    if backfill_result_usage(result_path):
                        usage_backfilled += 1
                    continue
                # When --out is present, treat JSONL membership as the source of truth
                # for resume so interrupted writers don't leave "invisible" skipped rows.
                # Fallback to result.json only when --out is not used.
                if not resume_requires_jsonl_membership:
                    result_path = args.runs_dir / iid / "result.json"
                    if result_path.exists():
                        if backfill_result_usage(result_path):
                            usage_backfilled += 1
                        continue
                filtered.append(task)
            tasks = filtered
            if usage_backfilled:
                print(f"[resume] usage_backfilled_results={usage_backfilled}")

    out_fh = None
    if args.out and not localization_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_fh = args.out.open(write_mode, encoding="utf-8")

    # Ensure Ctrl+C / SIGTERM tears down any detached stage subprocesses.
    watched_signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        watched_signals.append(signal.SIGHUP)
    previous_handlers: dict[int, signal.Handlers] = {}

    def _on_signal(_signum: int, _frame: object) -> None:
        # Keep signal handlers minimal; perform cleanup in normal control flow.
        raise KeyboardInterrupt

    for sig in watched_signals:
        previous_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _on_signal)

    def _write_result_row(result: Dict[str, Any]) -> None:
        if out_fh is None:
            return
        out_fh.write(json.dumps(result, ensure_ascii=True))
        out_fh.write("\n")
        out_fh.flush()

    results: List[Dict[str, Any]] = []
    try:
        if localization_only:
            print(f"[localize] phase=1 start instances={len(tasks)} mode={args.mode}")

            def _run_localization_task(task: Dict[str, Any]) -> Dict[str, Any]:
                return run_localization_only(
                    task,
                    task_file=args.task_file,
                    dataset_root=args.dataset_root,
                    runs_dir=args.runs_dir,
                    mode=args.mode,
                    localization_cmd_template=args.localization_cmd_template,
                    localization_timeout_s=args.localization_timeout,
                    resume=args.resume,
                    resume_use_stage_cache=resume_use_localization_stage_cache,
                    workspace_root=args.workspace_root,
                    sandbox_config=sandbox_config,
                )

            results = execute_tasks(
                tasks,
                workers=args.workers,
                runner=_run_localization_task,
                progress_prefix="localize",
            )
        elif repair_only:
            print(f"[run] phase=2 start instances={len(tasks)} mode={args.mode}")

            def _missing_localization_result(task: Dict[str, Any], reason: str) -> Dict[str, Any]:
                iid = safe_text(task.get("instance_id"))
                result = {
                    "instance_id": iid or None,
                    "mode": args.mode,
                    "status": "error",
                    "error": reason,
                    "localization_status": "failed",
                    "localization_error": reason,
                    "localization_predicted_files": [],
                    "predicted_diff": "",
                    "changed_files": [],
                    "localization_elapsed_sec": 0.0,
                    "repair_elapsed_sec": 0.0,
                    "elapsed_sec": 0.0,
                    "localization_usage": {},
                    "repair_usage": {},
                    "usage": {},
                    "localization_usage_complete": False,
                    "repair_usage_complete": False,
                    "usage_complete": False,
                }
                if iid:
                    run_dir = args.runs_dir / iid
                    run_dir.mkdir(parents=True, exist_ok=True)
                    write_json(run_dir / "result.json", result)
                return result

            def _run_repair_task(task: Dict[str, Any]) -> Dict[str, Any]:
                iid = safe_text(task.get("instance_id"))
                if not iid:
                    return _missing_localization_result(task, "missing_instance_id")
                precomputed = load_localization_stage_result(args.runs_dir, iid)
                if precomputed is None:
                    return _missing_localization_result(task, "missing_localization_stage_result")
                return run_one(
                    task,
                    task_file=args.task_file,
                    dataset_root=args.dataset_root,
                    runs_dir=args.runs_dir,
                    mode=args.mode,
                    repair_cmd_template=args.repair_cmd_template,
                    localization_cmd_template=args.localization_cmd_template,
                    timeout_s=args.timeout,
                    localization_timeout_s=args.localization_timeout,
                    keep_workdir=args.keep_workdir,
                    workspace_root=args.workspace_root,
                    sandbox_config=sandbox_config,
                    precomputed_localization=precomputed,
                )

            results = execute_tasks(
                tasks,
                workers=args.workers,
                runner=_run_repair_task,
                progress_prefix="run",
                on_result=_write_result_row,
            )
        elif args.localized_two_phase and args.mode == "localized":
            print(f"[localize] phase=1 start instances={len(tasks)} mode={args.mode}")

            def _run_localization_task(task: Dict[str, Any]) -> Dict[str, Any]:
                return run_localization_only(
                    task,
                    task_file=args.task_file,
                    dataset_root=args.dataset_root,
                    runs_dir=args.runs_dir,
                    mode=args.mode,
                    localization_cmd_template=args.localization_cmd_template,
                    localization_timeout_s=args.localization_timeout,
                    resume=args.resume,
                    resume_use_stage_cache=resume_use_localization_stage_cache,
                    workspace_root=args.workspace_root,
                    sandbox_config=sandbox_config,
                )

            localization_rows = execute_tasks(
                tasks,
                workers=args.workers,
                runner=_run_localization_task,
                progress_prefix="localize",
            )
            localization_by_id: Dict[str, Dict[str, Any]] = {}
            for row in localization_rows:
                iid = safe_text(row.get("instance_id"))
                if iid:
                    localization_by_id[iid] = row

            print(f"[run] phase=2 start instances={len(tasks)} mode={args.mode}")

            def _run_repair_task(task: Dict[str, Any]) -> Dict[str, Any]:
                iid = safe_text(task.get("instance_id"))
                precomputed = localization_by_id.get(iid) if iid else None
                if precomputed is None and iid:
                    precomputed = load_localization_stage_result(args.runs_dir, iid)
                return run_one(
                    task,
                    task_file=args.task_file,
                    dataset_root=args.dataset_root,
                    runs_dir=args.runs_dir,
                    mode=args.mode,
                    repair_cmd_template=args.repair_cmd_template,
                    localization_cmd_template=args.localization_cmd_template,
                    timeout_s=args.timeout,
                    localization_timeout_s=args.localization_timeout,
                    keep_workdir=args.keep_workdir,
                    workspace_root=args.workspace_root,
                    sandbox_config=sandbox_config,
                    precomputed_localization=precomputed,
                )

            results = execute_tasks(
                tasks,
                workers=args.workers,
                runner=_run_repair_task,
                progress_prefix="run",
                on_result=_write_result_row,
            )
        else:
            def _run_task(task: Dict[str, Any]) -> Dict[str, Any]:
                iid = safe_text(task.get("instance_id"))
                gold_files = gold_files_by_instance.get(iid, []) if iid else []
                return run_one(
                    task,
                    task_file=args.task_file,
                    dataset_root=args.dataset_root,
                    runs_dir=args.runs_dir,
                    mode=args.mode,
                    repair_cmd_template=args.repair_cmd_template,
                    localization_cmd_template=args.localization_cmd_template,
                    timeout_s=args.timeout,
                    localization_timeout_s=args.localization_timeout,
                    keep_workdir=args.keep_workdir,
                    workspace_root=args.workspace_root,
                    sandbox_config=sandbox_config,
                    gold_localization_files=gold_files,
                )

            results = execute_tasks(
                tasks,
                workers=args.workers,
                runner=_run_task,
                progress_prefix="run",
                on_result=_write_result_row,
            )
    except KeyboardInterrupt:
        try:
            kill_all_active_process_groups()
        except Exception:  # noqa: BLE001
            pass
        print("[run] interrupted: terminated active subprocess groups, lingering mini processes, and sandbox containers")
        return 130
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        if out_fh is not None:
            out_fh.close()

    print(f"[run] finished instances={len(results)} mode={args.mode} runs_dir={args.runs_dir}")
    return 0
