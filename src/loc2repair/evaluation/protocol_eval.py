#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from loc2repair.evaluation.protocol.io import (
    inject_resolved_flags,
    load_labels,
    load_run_rows,
    parse_harness_payload,
)
from loc2repair.evaluation.protocol.localization import build_localization_summary
from loc2repair.evaluation.protocol.metrics import build_summary, complete_rows_and_coverage
from loc2repair.evaluation.protocol.report import (
    complete_out_path,
    localization_out_path,
    pretty_json_dumps,
    round_floats,
)


def _arm_file_stem(arm_name: str) -> str:
    if arm_name.endswith("_loc"):
        return "localized"
    return arm_name


def _default_arm_harness(arm_dir: Path, arm_name: str) -> Path | None:
    path = arm_dir / f"{_arm_file_stem(arm_name)}.harness.eval.jsonl"
    return path if path.exists() else None


def _default_arm_predictions(arm_dir: Path, arm_name: str) -> Path | None:
    path = arm_dir / f"{_arm_file_stem(arm_name)}.jsonl"
    return path if path.exists() else None


def _localized_arm_names(repair_runs_dir: Path, requested: list[str] | None) -> list[str]:
    if requested:
        return requested
    return sorted(path.name for path in repair_runs_dir.iterdir() if path.is_dir() and path.name.endswith("_loc"))


def _write_summary_files(
    *,
    out: Path,
    arm_rows: Dict[str, Dict[str, Dict[str, Any]]],
    labels: Dict[str, Dict[str, Any]],
) -> None:
    complete_arm_rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm_name, rows in arm_rows.items():
        complete_rows, _ = complete_rows_and_coverage(arm_name, rows, labels)
        complete_arm_rows[arm_name] = complete_rows

    summary_all = round_floats(build_summary(arm_rows, labels, resolved_rows_by_arm=arm_rows))
    summary_complete = round_floats(build_summary(complete_arm_rows, labels, resolved_rows_by_arm=arm_rows))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(pretty_json_dumps(summary_all, ensure_ascii=True), encoding="utf-8")
    complete_out_path(out).write_text(pretty_json_dumps(summary_complete, ensure_ascii=True), encoding="utf-8")


def _write_localization_summary_files(
    *,
    out: Path,
    rows: Dict[str, Dict[str, Any]],
    labels: Dict[str, Dict[str, Any]],
) -> None:
    complete_rows, _ = complete_rows_and_coverage("localized", rows, labels)
    summary_all = round_floats(build_localization_summary({"localized": rows}, labels))
    summary_complete = round_floats(build_localization_summary({"localized": complete_rows}, labels))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(pretty_json_dumps(summary_all, ensure_ascii=True), encoding="utf-8")
    complete_out_path(out).write_text(pretty_json_dumps(summary_complete, ensure_ascii=True), encoding="utf-8")


def _run_repair_root_mode(args: argparse.Namespace) -> int:
    labels = load_labels(args.labels)
    repair_runs_dir = args.repair_runs_dir
    if repair_runs_dir is None:
        raise ValueError("--repair-runs-dir is required for repair-root mode")

    arm_names = ["baseline", *_localized_arm_names(repair_runs_dir, args.localized_arm), "gold_localized"]

    arm_rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm_name in arm_names:
        arm_dir = repair_runs_dir / arm_name
        predictions = _default_arm_predictions(arm_dir, arm_name)
        harness = _default_arm_harness(arm_dir, arm_name)
        rows = load_run_rows(arm_dir, predictions)
        harness_map = parse_harness_payload(harness) if harness is not None else None
        arm_rows[arm_name] = inject_resolved_flags(rows, harness_map)

    out = args.out or (repair_runs_dir / "eval.summary.json")
    _write_summary_files(out=out, arm_rows=arm_rows, labels=labels)

    for arm_name in arm_names:
        if not arm_name.endswith("_loc"):
            continue
        loc_out = repair_runs_dir / arm_name / "eval.summary.localization.json"
        _write_localization_summary_files(out=loc_out, rows=arm_rows[arm_name], labels=labels)

    print((args.out or (repair_runs_dir / "eval.summary.json")).read_text(encoding="utf-8"))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate loc-repair protocol: baseline vs localization-assisted")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--repair-runs-dir", type=Path, default=None)
    parser.add_argument("--localized-arm", action="append", default=None)

    parser.add_argument("--baseline-runs-dir", type=Path, default=None)
    parser.add_argument("--baseline-predictions", type=Path, default=None)
    parser.add_argument("--baseline-harness", type=Path, default=None)

    parser.add_argument("--localized-runs-dir", type=Path, default=None)
    parser.add_argument("--localized-predictions", type=Path, default=None)
    parser.add_argument("--localized-harness", type=Path, default=None)

    parser.add_argument("--gold-runs-dir", type=Path, default=None)
    parser.add_argument("--gold-predictions", type=Path, default=None)
    parser.add_argument("--gold-harness", type=Path, default=None)

    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repair_runs_dir is not None:
        return _run_repair_root_mode(args)

    if args.baseline_runs_dir is None or args.localized_runs_dir is None or args.gold_runs_dir is None:
        raise SystemExit("--baseline-runs-dir, --localized-runs-dir, and --gold-runs-dir are required.")

    labels = load_labels(args.labels)

    baseline_rows = load_run_rows(args.baseline_runs_dir, args.baseline_predictions)
    localized_rows = load_run_rows(args.localized_runs_dir, args.localized_predictions)
    gold_rows = load_run_rows(args.gold_runs_dir, args.gold_predictions)

    baseline_harness = parse_harness_payload(args.baseline_harness) if args.baseline_harness else None
    localized_harness = parse_harness_payload(args.localized_harness) if args.localized_harness else None
    gold_harness = parse_harness_payload(args.gold_harness) if args.gold_harness else None

    baseline_rows = inject_resolved_flags(baseline_rows, baseline_harness)
    localized_rows = inject_resolved_flags(localized_rows, localized_harness)
    gold_rows = inject_resolved_flags(gold_rows, gold_harness)

    arm_rows: Dict[str, Dict[str, Dict[str, Any]]] = {
        "baseline": baseline_rows,
        "localized": localized_rows,
        "gold_localized": gold_rows,
    }

    complete_arm_rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm_name, rows in arm_rows.items():
        complete_rows, _ = complete_rows_and_coverage(arm_name, rows, labels)
        complete_arm_rows[arm_name] = complete_rows
    summary_all = build_summary(arm_rows, labels, resolved_rows_by_arm=arm_rows)
    summary_complete = build_summary(complete_arm_rows, labels, resolved_rows_by_arm=arm_rows)
    localization_summary_all = build_localization_summary(arm_rows, labels)
    localization_summary_complete = build_localization_summary(complete_arm_rows, labels)
    summary_all = round_floats(summary_all)
    summary_complete = round_floats(summary_complete)
    localization_summary_all = round_floats(localization_summary_all)
    localization_summary_complete = round_floats(localization_summary_complete)
    summary_all_text = pretty_json_dumps(summary_all, ensure_ascii=True)
    summary_complete_text = pretty_json_dumps(summary_complete, ensure_ascii=True)
    localization_summary_all_text = pretty_json_dumps(localization_summary_all, ensure_ascii=True)
    localization_summary_complete_text = pretty_json_dumps(localization_summary_complete, ensure_ascii=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(summary_all_text, encoding="utf-8")
        complete_out = complete_out_path(args.out)
        complete_out.write_text(summary_complete_text, encoding="utf-8")
        localization_out = localization_out_path(args.out)
        localization_out.write_text(localization_summary_all_text, encoding="utf-8")
        localization_complete_out = complete_out_path(localization_out)
        localization_complete_out.write_text(localization_summary_complete_text, encoding="utf-8")

    print(summary_all_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
