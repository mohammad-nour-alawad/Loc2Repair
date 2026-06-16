from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_task_row(task_file: Path, instance_id: str) -> Dict[str, Any]:
    with task_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and str(row.get("instance_id") or "") == instance_id:
                return row
    raise RuntimeError(f"instance_id not found in task file: {instance_id}")


def normalized_repo_path(path: str) -> str:
    cleaned = path.strip().strip("`").strip("\"'").replace("\\", "/")
    cleaned = re.sub(r"\s+", "", cleaned)
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def safe_predicted_files(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    out: List[str] = []
    seen = set()
    for item in value:
        if not isinstance(item, str):
            continue
        path = normalized_repo_path(item)
        if not path or path in seen:
            continue
        seen.add(path)
        out.append(path)
    return out


def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        try:
            payload = json.loads(stripped[start : end + 1])
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            return None
    return None


def json_candidates(text: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not text.strip():
        return out

    direct = extract_json_obj(text)
    if direct is not None:
        out.append(direct)

    for match in re.finditer(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, flags=re.IGNORECASE):
        obj = extract_json_obj(match.group(1))
        if obj is not None:
            out.append(obj)

    for match in re.finditer(r"\{[^\{\}]{20,}\}", text):
        obj = extract_json_obj(match.group(0))
        if obj is not None:
            out.append(obj)
    return out


def runtime_log_segment(text: str) -> str:
    marker = re.search(r"mini-swe-agent\s*\(step\s+\d+\s*,\s*\$[0-9]+(?:\.[0-9]+)?\s*\):", text, flags=re.IGNORECASE)
    if not marker:
        return text
    return text[marker.start() :]
