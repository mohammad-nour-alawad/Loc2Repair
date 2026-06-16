#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def _safe_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    return str(value).strip()


def _read_result(path: Path) -> Dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_id_list(path: Path, ids: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(sorted(set(ids)))
    if text:
        text += "\n"
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize a loc-repair runs directory and optionally emit retry ID lists."
    )
    parser.add_argument("--runs-dir", type=Path, required=True, help="Arm runs dir, e.g. .../protocol_gitdiff/baseline")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory for generated ID lists and summary JSON",
    )
    args = parser.parse_args()

    if not args.runs_dir.exists():
        raise FileNotFoundError(f"runs dir not found: {args.runs_dir}")

    status_counts: Counter[str] = Counter()
    localization_status_counts: Counter[str] = Counter()
    all_ids: List[str] = []
    missing_result_ids: List[str] = []
    parse_failed_ids: List[str] = []
    non_ok_ids: List[str] = []
    empty_diff_ids: List[str] = []
    localization_non_ok_ids: List[str] = []

    run_dirs = sorted([p for p in args.runs_dir.iterdir() if p.is_dir()])
    for run_dir in run_dirs:
        iid = run_dir.name
        all_ids.append(iid)

        result_path = run_dir / "result.json"
        if not result_path.exists():
            missing_result_ids.append(iid)
            continue

        row = _read_result(result_path)
        if row is None:
            parse_failed_ids.append(iid)
            continue

        status = _safe_text(row.get("status")).lower() or "missing"
        localization_status = _safe_text(row.get("localization_status")).lower() or "missing"
        status_counts[status] += 1
        localization_status_counts[localization_status] += 1

        if status != "ok":
            non_ok_ids.append(iid)

        predicted_diff = row.get("predicted_diff")
        if not isinstance(predicted_diff, str) or not predicted_diff.strip():
            empty_diff_ids.append(iid)

        if localization_status in {"timeout", "failed", "empty"}:
            localization_non_ok_ids.append(iid)

    retry_ids = sorted(set(non_ok_ids + empty_diff_ids + missing_result_ids + parse_failed_ids))

    summary = {
        "runs_dir": str(args.runs_dir),
        "run_dirs_total": len(run_dirs),
        "status_counts": dict(sorted(status_counts.items())),
        "localization_status_counts": dict(sorted(localization_status_counts.items())),
        "missing_result_count": len(missing_result_ids),
        "parse_failed_count": len(parse_failed_ids),
        "non_ok_count": len(non_ok_ids),
        "empty_diff_count": len(empty_diff_ids),
        "localization_non_ok_count": len(localization_non_ok_ids),
        "retry_candidate_count": len(retry_ids),
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2))

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        _write_id_list(args.out_dir / "non_ok.ids.txt", non_ok_ids)
        _write_id_list(args.out_dir / "empty_diff.ids.txt", empty_diff_ids)
        _write_id_list(args.out_dir / "localization_non_ok.ids.txt", localization_non_ok_ids)
        _write_id_list(args.out_dir / "missing_result.ids.txt", missing_result_ids)
        _write_id_list(args.out_dir / "parse_failed.ids.txt", parse_failed_ids)
        _write_id_list(args.out_dir / "retry_candidates.ids.txt", retry_ids)
        (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
