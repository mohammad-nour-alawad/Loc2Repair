from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from loc2repair.utils.io import read_json, read_jsonl
from loc2repair.utils.text import safe_text

from .usage import inject_usage_backfill


def load_run_rows(runs_dir: Path, predictions: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    rows = []
    if predictions is not None:
        rows = read_jsonl(predictions)
    else:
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
                rows.append(payload)

    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if isinstance(row, dict):
            row = inject_usage_backfill(row, runs_dir)
        iid = safe_text(row.get("instance_id"))
        if iid:
            out[iid] = row
    return out


def load_labels(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in read_jsonl(path):
        iid = safe_text(row.get("instance_id"))
        if iid:
            out[iid] = row
    return out


def parse_harness_payload(path: Path) -> Dict[str, bool]:
    if not path.exists():
        raise FileNotFoundError(f"harness results file not found: {path}")

    # Try JSONL first.
    try:
        mapping: Dict[str, bool] = {}
        rows = read_jsonl(path)
        if rows:
            for row in rows:
                iid = safe_text(row.get("instance_id") or row.get("id"))
                if not iid:
                    continue
                resolved = row.get("resolved")
                if isinstance(resolved, bool):
                    mapping[iid] = resolved
                elif isinstance(row.get("status"), str):
                    status = safe_text(row.get("status")).lower()
                    mapping[iid] = status in {"resolved", "passed", "success", "fixed"}
            if mapping:
                return mapping
    except Exception:  # noqa: BLE001
        pass

    payload = read_json(path)
    if isinstance(payload, dict):
        mapping: Dict[str, bool] = {}

        resolved_ids = payload.get("resolved_ids") or payload.get("resolved_instances")
        if isinstance(resolved_ids, list):
            for iid in resolved_ids:
                if isinstance(iid, str) and iid.strip():
                    mapping[iid.strip()] = True

        rows = payload.get("results") or payload.get("instances")
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                iid = safe_text(row.get("instance_id") or row.get("id"))
                if not iid:
                    continue
                resolved = row.get("resolved")
                if isinstance(resolved, bool):
                    mapping[iid] = resolved
                    continue
                status = safe_text(row.get("status")).lower()
                if status:
                    mapping[iid] = status in {"resolved", "passed", "success", "fixed"}

        if mapping:
            return mapping

    raise ValueError(f"Could not parse harness results from {path}")


def inject_resolved_flags(rows: Dict[str, Dict[str, Any]], harness_map: Optional[Dict[str, bool]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for iid, row in rows.items():
        row_out = dict(row)
        resolved: Optional[bool] = None
        if harness_map is not None and iid in harness_map:
            resolved = bool(harness_map[iid])
        else:
            raw = row.get("resolved")
            if isinstance(raw, bool):
                resolved = raw
        row_out["resolved"] = resolved
        out[iid] = row_out
    return out
