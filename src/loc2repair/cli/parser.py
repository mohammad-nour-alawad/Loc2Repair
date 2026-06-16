from __future__ import annotations

import argparse

from .commands import (
    cmd_build_harness_predictions,
    cmd_eval_protocol,
    cmd_export_verified,
    cmd_normalize_harness_results,
    cmd_prepare,
    cmd_run_baseline,
    cmd_run_gold_localized,
    cmd_run_localized,
    cmd_run_protocol,
    cmd_summarize_runs,
)
from .constants import (
    DEFAULT_EXPORT_ROOT,
    DEFAULT_LOCALIZATION_CMD,
    DEFAULT_LOCALIZED_ARM,
    DEFAULT_PROTOCOL_ROOT,
    DEFAULT_REPAIR_CMD,
    DEFAULT_REPAIR_RUN_ROOT,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Loc2Repair protocol runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser("export-verified", help="Export SWE-bench Verified data to local dataset format")
    p_export.add_argument("--split", default="test")
    p_export.add_argument("--out-root", default=DEFAULT_EXPORT_ROOT)
    p_export.add_argument("--start-index", type=int, default=0)
    p_export.add_argument("--limit", type=int, default=None)
    p_export.add_argument("--append-manifest", action="store_true")
    p_export.set_defaults(func=cmd_export_verified)

    p_prepare = sub.add_parser("prepare", help="Build protocol tasks/labels from exported dataset")
    p_prepare.add_argument("--dataset-root", default=DEFAULT_EXPORT_ROOT)
    p_prepare.add_argument("--out-root", default=DEFAULT_PROTOCOL_ROOT)
    p_prepare.add_argument("--split-name", default="verified_test")
    p_prepare.add_argument("--limit", type=int, default=None)
    p_prepare.add_argument("--log-every", type=int, default=50)
    p_prepare.set_defaults(func=cmd_prepare)

    p_baseline = sub.add_parser("run-baseline", help="Run baseline repair arm")
    p_baseline.add_argument("--task-file", default=f"{DEFAULT_PROTOCOL_ROOT}/tasks/verified_test.jsonl")
    p_baseline.add_argument("--dataset-root", default=DEFAULT_EXPORT_ROOT)
    p_baseline.add_argument("--runs-dir", default=f"{DEFAULT_REPAIR_RUN_ROOT}/baseline")
    p_baseline.add_argument("--out", default=f"{DEFAULT_REPAIR_RUN_ROOT}/baseline/baseline.jsonl")
    p_baseline.add_argument("--repair-cmd-template", default=DEFAULT_REPAIR_CMD)
    p_baseline.add_argument("--timeout", type=int, default=1800)
    p_baseline.add_argument("--localization-timeout", type=int, default=90)
    p_baseline.add_argument("--workers", type=int, default=1)
    p_baseline.add_argument("--limit", type=int, default=None)
    p_baseline.add_argument("--resume", action="store_true")
    p_baseline.add_argument("--keep-workdir", action="store_true")
    p_baseline.set_defaults(func=cmd_run_baseline)

    p_loc = sub.add_parser("run-localized", help="Run localization-assisted repair arm")
    p_loc.add_argument("--task-file", default=f"{DEFAULT_PROTOCOL_ROOT}/tasks/verified_test.jsonl")
    p_loc.add_argument("--dataset-root", default=DEFAULT_EXPORT_ROOT)
    p_loc.add_argument("--runs-dir", default=f"{DEFAULT_REPAIR_RUN_ROOT}/{DEFAULT_LOCALIZED_ARM}")
    p_loc.add_argument("--out", default=f"{DEFAULT_REPAIR_RUN_ROOT}/{DEFAULT_LOCALIZED_ARM}/localized.jsonl")
    p_loc.add_argument("--repair-cmd-template", default=DEFAULT_REPAIR_CMD)
    p_loc.add_argument("--localization-cmd-template", default=DEFAULT_LOCALIZATION_CMD)
    p_loc.add_argument("--timeout", type=int, default=1800)
    p_loc.add_argument("--localization-timeout", type=int, default=90)
    p_loc.add_argument("--workers", type=int, default=1)
    p_loc.add_argument("--limit", type=int, default=None)
    p_loc.add_argument("--resume", action="store_true")
    p_loc.add_argument("--localized-two-phase", action="store_true")
    p_loc.add_argument(
        "--localized-phase",
        choices=["all", "localization", "repair"],
        default="all",
        help="Run all stages (default), only localization, or only repair with cached localization outputs.",
    )
    p_loc.add_argument("--keep-workdir", action="store_true")
    p_loc.set_defaults(func=cmd_run_localized)

    p_gold_loc = sub.add_parser("run-gold-localized", help="Run gold-localized repair arm (perfect localization)")
    p_gold_loc.add_argument("--task-file", default=f"{DEFAULT_PROTOCOL_ROOT}/tasks/verified_test.jsonl")
    p_gold_loc.add_argument("--labels-file", default=f"{DEFAULT_PROTOCOL_ROOT}/labels/verified_test.jsonl")
    p_gold_loc.add_argument("--dataset-root", default=DEFAULT_EXPORT_ROOT)
    p_gold_loc.add_argument("--runs-dir", default=f"{DEFAULT_REPAIR_RUN_ROOT}/gold_localized")
    p_gold_loc.add_argument("--out", default=f"{DEFAULT_REPAIR_RUN_ROOT}/gold_localized/gold_localized.jsonl")
    p_gold_loc.add_argument("--repair-cmd-template", default=DEFAULT_REPAIR_CMD)
    p_gold_loc.add_argument("--timeout", type=int, default=1800)
    p_gold_loc.add_argument("--localization-timeout", type=int, default=90)
    p_gold_loc.add_argument("--workers", type=int, default=1)
    p_gold_loc.add_argument("--limit", type=int, default=None)
    p_gold_loc.add_argument("--resume", action="store_true")
    p_gold_loc.add_argument("--keep-workdir", action="store_true")
    p_gold_loc.set_defaults(func=cmd_run_gold_localized)

    p_proto = sub.add_parser(
        "run-protocol",
        help="Run baseline + localized + gold_localized in one command",
    )
    p_proto.add_argument("--task-file", default=f"{DEFAULT_PROTOCOL_ROOT}/tasks/verified_test.jsonl")
    p_proto.add_argument("--labels-file", default=f"{DEFAULT_PROTOCOL_ROOT}/labels/verified_test.jsonl")
    p_proto.add_argument("--dataset-root", default=DEFAULT_EXPORT_ROOT)
    p_proto.add_argument("--runs-base", default=DEFAULT_REPAIR_RUN_ROOT)
    p_proto.add_argument("--localized-arm", default=DEFAULT_LOCALIZED_ARM)
    p_proto.add_argument("--repair-cmd-template", default=DEFAULT_REPAIR_CMD)
    p_proto.add_argument("--localization-cmd-template", default=DEFAULT_LOCALIZATION_CMD)
    p_proto.add_argument("--timeout", type=int, default=1800)
    p_proto.add_argument("--localization-timeout", type=int, default=90)
    p_proto.add_argument("--workers", type=int, default=1)
    p_proto.add_argument("--limit", type=int, default=None)
    p_proto.add_argument("--resume", action="store_true")
    p_proto.add_argument("--keep-workdir", action="store_true")
    p_proto.set_defaults(func=cmd_run_protocol)

    p_eval = sub.add_parser("eval-protocol", help="Aggregate metrics and paired deltas")
    p_eval.add_argument("--labels", default=f"{DEFAULT_PROTOCOL_ROOT}/labels/verified_test.jsonl")
    p_eval.add_argument("--repair-runs-dir", default=None)
    p_eval.add_argument("--localized-arm", action="append", default=None)
    p_eval.add_argument("--baseline-runs-dir", default=f"{DEFAULT_REPAIR_RUN_ROOT}/baseline")
    p_eval.add_argument("--baseline-predictions", default=None)
    p_eval.add_argument("--baseline-harness", default=None)
    p_eval.add_argument("--localized-runs-dir", default=f"{DEFAULT_REPAIR_RUN_ROOT}/{DEFAULT_LOCALIZED_ARM}")
    p_eval.add_argument("--localized-predictions", default=None)
    p_eval.add_argument("--localized-harness", default=None)
    p_eval.add_argument("--gold-runs-dir", default=f"{DEFAULT_REPAIR_RUN_ROOT}/gold_localized")
    p_eval.add_argument("--gold-predictions", default=None)
    p_eval.add_argument("--gold-harness", default=None)
    p_eval.add_argument("--out", default=None)
    p_eval.set_defaults(func=cmd_eval_protocol)

    p_harness_pred = sub.add_parser(
        "build-harness-predictions",
        help="Build SWE-bench harness predictions from per-instance result.json outputs",
    )
    p_harness_pred.add_argument("--runs-dir", required=True)
    p_harness_pred.add_argument("--out", required=True)
    p_harness_pred.add_argument("--format", choices=["jsonl", "json"], default="jsonl")
    p_harness_pred.add_argument("--include-non-ok", action="store_true")
    p_harness_pred.add_argument("--include-empty-diff", action="store_true")
    p_harness_pred.add_argument("--model-name-or-path", default=None)
    p_harness_pred.set_defaults(func=cmd_build_harness_predictions)

    p_harness_norm = sub.add_parser(
        "normalize-harness-results",
        help="Normalize harness output into instance_id/resolved mapping for eval-protocol",
    )
    p_harness_norm.add_argument("--in", dest="input_path", required=True)
    p_harness_norm.add_argument("--out", required=True)
    p_harness_norm.add_argument("--all-instance-ids-from", default=None)
    p_harness_norm.set_defaults(func=cmd_normalize_harness_results)

    p_summarize = sub.add_parser("summarize-runs", help="Summarize one arm runs directory")
    p_summarize.add_argument("--runs-dir", required=True)
    p_summarize.add_argument("--out-dir", default=None)
    p_summarize.set_defaults(func=cmd_summarize_runs)

    return p
