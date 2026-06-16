#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from loc2repair.utils.io import read_json, read_jsonl, write_json, write_jsonl
from loc2repair.utils.text import safe_text


def _iter_result_rows(runs_dir: Path) -> Iterable[Dict[str, Any]]:
    if not runs_dir.exists():
        raise FileNotFoundError(f"runs directory not found: {runs_dir}")
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        result_path = child / "result.json"
        if not result_path.exists():
            continue
        payload = read_json(result_path)
        if isinstance(payload, dict):
            yield payload


def _extract_predictions(
    rows: Iterable[Dict[str, Any]],
    *,
    include_non_ok: bool,
    include_empty_diff: bool,
    model_name_or_path: str,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    out: List[Dict[str, str]] = []
    stats = {
        "total_rows": 0,
        "kept_rows": 0,
        "skip_missing_instance": 0,
        "skip_non_ok": 0,
        "skip_empty_diff": 0,
    }

    for row in rows:
        stats["total_rows"] += 1
        iid = safe_text(row.get("instance_id"))
        if not iid:
            stats["skip_missing_instance"] += 1
            continue

        status = safe_text(row.get("status")).lower()
        if not include_non_ok and status and status != "ok":
            stats["skip_non_ok"] += 1
            continue

        patch = row.get("predicted_diff")
        patch_text = patch if isinstance(patch, str) else ""
        if not include_empty_diff and not patch_text.strip():
            stats["skip_empty_diff"] += 1
            continue

        out.append(
            {
                "instance_id": iid,
                "model_name_or_path": model_name_or_path,
                "model_patch": patch_text,
            }
        )
        stats["kept_rows"] += 1

    return out, stats


def _load_instance_ids(path: Path) -> Set[str]:
    # Supports jsonl rows with instance_id/id and json list or dict payloads.
    ids: Set[str] = set()
    try:
        for row in read_jsonl(path):
            iid = safe_text(row.get("instance_id") or row.get("id"))
            if iid:
                ids.add(iid)
        if ids:
            return ids
    except Exception:  # noqa: BLE001
        pass

    payload = read_json(path)
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                iid = safe_text(item.get("instance_id") or item.get("id"))
                if iid:
                    ids.add(iid)
    elif isinstance(payload, dict):
        rows = payload.get("results") or payload.get("instances")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    iid = safe_text(row.get("instance_id") or row.get("id"))
                    if iid:
                        ids.add(iid)
        for key in ("resolved_ids", "resolved_instances", "unresolved_ids", "unresolved_instances"):
            values = payload.get(key)
            if isinstance(values, list):
                for iid in values:
                    text = safe_text(iid)
                    if text:
                        ids.add(text)
    return ids


def _coerce_resolved_from_row(row: Dict[str, Any]) -> Optional[bool]:
    raw = row.get("resolved")
    if isinstance(raw, bool):
        return raw
    status = safe_text(row.get("status")).lower()
    if not status:
        return None
    if status in {"resolved", "passed", "success", "fixed"}:
        return True
    if status in {"unresolved", "failed", "error", "timeout", "not_resolved"}:
        return False
    return None


def _parse_harness_like_payload(path: Path) -> Dict[str, bool]:
    # Try JSONL first.
    mapping: Dict[str, bool] = {}
    try:
        rows = read_jsonl(path)
        if rows:
            for row in rows:
                iid = safe_text(row.get("instance_id") or row.get("id"))
                if not iid:
                    continue
                resolved = _coerce_resolved_from_row(row)
                if isinstance(resolved, bool):
                    mapping[iid] = resolved
            if mapping:
                return mapping
    except Exception:  # noqa: BLE001
        pass

    payload = read_json(path)
    if isinstance(payload, dict):
        for key in ("resolved_ids", "resolved_instances"):
            values = payload.get(key)
            if isinstance(values, list):
                for iid in values:
                    text = safe_text(iid)
                    if text:
                        mapping[text] = True

        for key in ("unresolved_ids", "unresolved_instances"):
            values = payload.get(key)
            if isinstance(values, list):
                for iid in values:
                    text = safe_text(iid)
                    if text:
                        mapping[text] = False

        rows = payload.get("results") or payload.get("instances")
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                iid = safe_text(row.get("instance_id") or row.get("id"))
                if not iid:
                    continue
                resolved = _coerce_resolved_from_row(row)
                if isinstance(resolved, bool):
                    mapping[iid] = resolved

    elif isinstance(payload, list):
        for row in payload:
            if not isinstance(row, dict):
                continue
            iid = safe_text(row.get("instance_id") or row.get("id"))
            if not iid:
                continue
            resolved = _coerce_resolved_from_row(row)
            if isinstance(resolved, bool):
                mapping[iid] = resolved

    if mapping:
        return mapping
    raise ValueError(f"Could not parse harness results from {path}")


def cmd_build_predictions(args: argparse.Namespace) -> int:
    model_name_or_path = (
        safe_text(args.model_name_or_path)
        or safe_text(os.environ.get("REPAIR_MODEL"))
        or safe_text(os.environ.get("MSWEA_MODEL_NAME"))
        or safe_text(os.environ.get("LLM_MODEL"))
        or "loc-repair-bench"
    )
    rows = list(_iter_result_rows(Path(args.runs_dir)))
    predictions, stats = _extract_predictions(
        rows,
        include_non_ok=bool(args.include_non_ok),
        include_empty_diff=bool(args.include_empty_diff),
        model_name_or_path=model_name_or_path,
    )

    out_path = Path(args.out)
    if args.format == "json":
        write_json(out_path, predictions)
    else:
        write_jsonl(out_path, predictions)

    print(
        json.dumps(
            {
                "out": str(out_path),
                "format": args.format,
                "model_name_or_path": model_name_or_path,
                **stats,
            },
            ensure_ascii=True,
        )
    )
    return 0


def cmd_normalize_results(args: argparse.Namespace) -> int:
    mapping = _parse_harness_like_payload(Path(args.input_path))
    source_ids: Set[str] = set(mapping.keys())

    if args.all_instance_ids_from:
        expected_ids = _load_instance_ids(Path(args.all_instance_ids_from))
        if expected_ids:
            for iid in expected_ids:
                mapping.setdefault(iid, False)
            source_ids = expected_ids

    rows = [{"instance_id": iid, "resolved": bool(mapping[iid])} for iid in sorted(source_ids)]
    out_path = Path(args.out)
    write_jsonl(out_path, rows)
    print(
        json.dumps(
            {
                "out": str(out_path),
                "rows": len(rows),
                "resolved_true": sum(1 for row in rows if row["resolved"]),
                "resolved_false": sum(1 for row in rows if not row["resolved"]),
            },
            ensure_ascii=True,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Helpers for SWE-bench harness I/O")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pred = sub.add_parser(
        "build-predictions",
        help="Create SWE-bench predictions payload from runs/*/result.json files",
    )
    p_pred.add_argument("--runs-dir", required=True)
    p_pred.add_argument("--out", required=True)
    p_pred.add_argument("--format", choices=["jsonl", "json"], default="jsonl")
    p_pred.add_argument("--include-non-ok", action="store_true")
    p_pred.add_argument("--include-empty-diff", action="store_true")
    p_pred.add_argument(
        "--model-name-or-path",
        default=None,
        help="Model identifier to include in harness prediction rows. Defaults to REPAIR_MODEL/MSWEA_MODEL_NAME/LLM_MODEL/loc-repair-bench.",
    )
    p_pred.set_defaults(func=cmd_build_predictions)

    p_norm = sub.add_parser(
        "normalize-results",
        help="Normalize harness output into JSONL rows: instance_id,resolved",
    )
    p_norm.add_argument("--in", dest="input_path", required=True)
    p_norm.add_argument("--out", required=True)
    p_norm.add_argument(
        "--all-instance-ids-from",
        default=None,
        help="Optional labels/predictions file to fill missing instance_ids as resolved=false",
    )
    p_norm.set_defaults(func=cmd_normalize_results)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
