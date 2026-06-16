from __future__ import annotations

import argparse

from .constants import (
    EVALUATE_MODULE,
    EXPORT_MODULE,
    HARNESS_TOOLS_MODULE,
    PREPARE_MODULE,
    RUN_AGENT_MODULE,
    SUMMARIZE_RUNS_MODULE,
)
from .process import python_module_cmd, run_command


def cmd_export_verified(args: argparse.Namespace) -> int:
    cmd = python_module_cmd(
        EXPORT_MODULE,
        [
            "--split",
            args.split,
            "--out-root",
            args.out_root,
            "--start-index",
            str(args.start_index),
        ],
    )
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    if args.append_manifest:
        cmd.append("--append-manifest")
    return run_command(cmd)


def cmd_prepare(args: argparse.Namespace) -> int:
    cmd = python_module_cmd(
        PREPARE_MODULE,
        [
            "--dataset-root",
            args.dataset_root,
            "--out-root",
            args.out_root,
            "--split-name",
            args.split_name,
            "--log-every",
            str(args.log_every),
        ],
    )
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    return run_command(cmd)


def _run_arm(
    *,
    mode: str,
    task_file: str,
    dataset_root: str,
    runs_dir: str,
    out_jsonl: str,
    labels_file: str | None,
    repair_cmd_template: str,
    localization_cmd_template: str | None,
    timeout: int,
    localization_timeout: int,
    workers: int,
    limit: int | None,
    resume: bool,
    keep_workdir: bool,
    localized_two_phase: bool = False,
    localized_phase: str = "all",
) -> int:
    cmd = python_module_cmd(
        RUN_AGENT_MODULE,
        [
            "--task-file",
            task_file,
            "--dataset-root",
            dataset_root,
            "--runs-dir",
            runs_dir,
            "--mode",
            mode,
            "--repair-cmd-template",
            repair_cmd_template,
            "--timeout",
            str(timeout),
            "--localization-timeout",
            str(localization_timeout),
            "--workers",
            str(workers),
            "--out",
            out_jsonl,
        ],
    )
    if labels_file:
        cmd.extend(["--labels-file", labels_file])
    if localization_cmd_template:
        cmd.extend(["--localization-cmd-template", localization_cmd_template])
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    if resume:
        cmd.append("--resume")
    if localized_two_phase:
        cmd.append("--localized-two-phase")
    if localized_phase != "all":
        cmd.extend(["--localized-phase", localized_phase])
    if keep_workdir:
        cmd.append("--keep-workdir")
    return run_command(cmd)


def cmd_run_baseline(args: argparse.Namespace) -> int:
    return _run_arm(
        mode="baseline",
        task_file=args.task_file,
        dataset_root=args.dataset_root,
        runs_dir=args.runs_dir,
        out_jsonl=args.out,
        labels_file=None,
        repair_cmd_template=args.repair_cmd_template,
        localization_cmd_template=None,
        timeout=args.timeout,
        localization_timeout=args.localization_timeout,
        workers=args.workers,
        limit=args.limit,
        resume=args.resume,
        keep_workdir=args.keep_workdir,
    )


def cmd_run_localized(args: argparse.Namespace) -> int:
    return _run_arm(
        mode="localized",
        task_file=args.task_file,
        dataset_root=args.dataset_root,
        runs_dir=args.runs_dir,
        out_jsonl=args.out,
        labels_file=None,
        repair_cmd_template=args.repair_cmd_template,
        localization_cmd_template=args.localization_cmd_template,
        timeout=args.timeout,
        localization_timeout=args.localization_timeout,
        workers=args.workers,
        limit=args.limit,
        resume=args.resume,
        keep_workdir=args.keep_workdir,
        localized_two_phase=getattr(args, "localized_two_phase", False),
        localized_phase=getattr(args, "localized_phase", "all"),
    )


def cmd_run_gold_localized(args: argparse.Namespace) -> int:
    return _run_arm(
        mode="gold_localized",
        task_file=args.task_file,
        dataset_root=args.dataset_root,
        runs_dir=args.runs_dir,
        out_jsonl=args.out,
        labels_file=args.labels_file,
        repair_cmd_template=args.repair_cmd_template,
        localization_cmd_template=None,
        timeout=args.timeout,
        localization_timeout=args.localization_timeout,
        workers=args.workers,
        limit=args.limit,
        resume=args.resume,
        keep_workdir=args.keep_workdir,
    )


def cmd_run_protocol(args: argparse.Namespace) -> int:
    localized_base = f"{args.runs_base}/{args.localized_arm}"
    rc = cmd_run_baseline(
        argparse.Namespace(
            task_file=args.task_file,
            dataset_root=args.dataset_root,
            runs_dir=f"{args.runs_base}/baseline",
            out=f"{args.runs_base}/baseline/baseline.jsonl",
            labels_file=None,
            repair_cmd_template=args.repair_cmd_template,
            timeout=args.timeout,
            localization_timeout=args.localization_timeout,
            workers=args.workers,
            limit=args.limit,
            resume=args.resume,
            keep_workdir=args.keep_workdir,
        )
    )
    if rc != 0:
        return rc

    rc = cmd_run_localized(
        argparse.Namespace(
            task_file=args.task_file,
            dataset_root=args.dataset_root,
            runs_dir=localized_base,
            out=f"{localized_base}/localized.jsonl",
            labels_file=None,
            repair_cmd_template=args.repair_cmd_template,
            localization_cmd_template=args.localization_cmd_template,
            timeout=args.timeout,
            localization_timeout=args.localization_timeout,
            workers=args.workers,
            limit=args.limit,
            resume=args.resume,
            keep_workdir=args.keep_workdir,
            localized_two_phase=True,
        )
    )
    if rc != 0:
        return rc

    rc = cmd_run_gold_localized(
        argparse.Namespace(
            task_file=args.task_file,
            dataset_root=args.dataset_root,
            runs_dir=f"{args.runs_base}/gold_localized",
            out=f"{args.runs_base}/gold_localized/gold_localized.jsonl",
            labels_file=args.labels_file,
            repair_cmd_template=args.repair_cmd_template,
            timeout=args.timeout,
            localization_timeout=args.localization_timeout,
            workers=args.workers,
            limit=args.limit,
            resume=args.resume,
            keep_workdir=args.keep_workdir,
        )
    )
    return rc


def cmd_eval_protocol(args: argparse.Namespace) -> int:
    cmd = python_module_cmd(
        EVALUATE_MODULE,
        [
            "--labels",
            args.labels,
        ],
    )
    if args.repair_runs_dir:
        cmd.extend(["--repair-runs-dir", args.repair_runs_dir])
        for localized_arm in args.localized_arm or []:
            cmd.extend(["--localized-arm", localized_arm])
    else:
        cmd.extend(
            [
                "--baseline-runs-dir",
                args.baseline_runs_dir,
                "--localized-runs-dir",
                args.localized_runs_dir,
                "--gold-runs-dir",
                args.gold_runs_dir,
            ]
        )

    if args.baseline_predictions:
        cmd.extend(["--baseline-predictions", args.baseline_predictions])
    if args.localized_predictions:
        cmd.extend(["--localized-predictions", args.localized_predictions])
    if args.baseline_harness:
        cmd.extend(["--baseline-harness", args.baseline_harness])
    if args.localized_harness:
        cmd.extend(["--localized-harness", args.localized_harness])
    if args.gold_predictions:
        cmd.extend(["--gold-predictions", args.gold_predictions])
    if args.gold_harness:
        cmd.extend(["--gold-harness", args.gold_harness])

    if args.out:
        cmd.extend(["--out", args.out])

    return run_command(cmd)


def cmd_build_harness_predictions(args: argparse.Namespace) -> int:
    cmd = python_module_cmd(
        HARNESS_TOOLS_MODULE,
        [
            "build-predictions",
            "--runs-dir",
            args.runs_dir,
            "--out",
            args.out,
            "--format",
            args.format,
        ],
    )
    if args.include_non_ok:
        cmd.append("--include-non-ok")
    if args.include_empty_diff:
        cmd.append("--include-empty-diff")
    if args.model_name_or_path:
        cmd.extend(["--model-name-or-path", args.model_name_or_path])
    return run_command(cmd)


def cmd_normalize_harness_results(args: argparse.Namespace) -> int:
    cmd = python_module_cmd(
        HARNESS_TOOLS_MODULE,
        [
            "normalize-results",
            "--in",
            args.input_path,
            "--out",
            args.out,
        ],
    )
    if args.all_instance_ids_from:
        cmd.extend(["--all-instance-ids-from", args.all_instance_ids_from])
    return run_command(cmd)


def cmd_summarize_runs(args: argparse.Namespace) -> int:
    cmd = python_module_cmd(
        SUMMARIZE_RUNS_MODULE,
        [
            "--runs-dir",
            args.runs_dir,
        ],
    )
    if args.out_dir:
        cmd.extend(["--out-dir", args.out_dir])
    return run_command(cmd)
