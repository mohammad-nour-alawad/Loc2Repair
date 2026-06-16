from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .shared import now_iso
from .usage import merge_usage


def load_existing_trace(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
    except (OSError, json.JSONDecodeError):
        return {}
    return {}


def append_trace_events(
    payload: Dict[str, Any],
    *,
    command: str,
    exit_code: int,
    duration_sec: float,
    error: str,
    usage: Dict[str, float],
    step_events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    events = payload.get("events")
    if not isinstance(events, list):
        events = []
    events = [e for e in events if isinstance(e, dict)]

    if step_events:
        events.extend(step_events)

    events.append(
        {
            "ts": now_iso(),
            "action": "run_command",
            "target": command,
            "exit_code": exit_code,
            "duration_sec": duration_sec,
        }
    )
    events.append(
        {
            "ts": now_iso(),
            "action": "finish",
            "success": exit_code == 0 and not error,
            "error": error or None,
        }
    )

    payload["events"] = events
    if usage:
        existing_usage = payload.get("usage")
        if isinstance(existing_usage, dict):
            merged = dict(existing_usage)
            merged.update(usage)
            payload["usage"] = merged
        else:
            payload["usage"] = usage
    return payload


def write_trace_usage(trace_file: Path, usage: Dict[str, float]) -> None:
    if not usage:
        return
    payload = load_existing_trace(trace_file)
    existing_usage = payload.get("usage")
    merged: Dict[str, float] = {}
    if isinstance(existing_usage, dict):
        for key, value in existing_usage.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                merged[str(key)] = float(value)

    merged = merge_usage(merged, usage)
    payload["usage"] = merged
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    trace_file.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def extract_step_events_from_text(text: str) -> List[Dict[str, Any]]:
    if not text.strip():
        return []

    events: List[Dict[str, Any]] = []
    seen_targets = set()
    pattern = re.compile(r"mini-swe-agent\s*\(step\s+(\d+)\s*,\s*\$([0-9]+(?:\.[0-9]+)?)\s*\):", flags=re.IGNORECASE)
    matches = list(pattern.finditer(text))
    if not matches:
        return events

    for idx, match in enumerate(matches):
        step_text_start = match.end()
        step_text_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = text[step_text_start:step_text_end]

        step_raw = (match.group(1) or "").strip()
        cost_raw = (match.group(2) or "").strip()
        try:
            step_num = int(step_raw)
        except ValueError:
            continue

        try:
            step_cost = float(cost_raw)
        except ValueError:
            step_cost = None

        cmd_match = re.search(r"```bash\s*([\s\S]*?)```", block, flags=re.IGNORECASE)
        target = (cmd_match.group(1) if cmd_match else "").strip()
        if target:
            target = target.replace("\r\n", "\n").replace("\r", "\n")
        else:
            target = f"mini_step_{step_num}"

        key = (step_num, target)
        if key in seen_targets:
            continue
        seen_targets.add(key)

        returncode = None
        rc_match = re.search(r"<returncode>\s*(-?\d+)\s*</returncode>", block, flags=re.IGNORECASE)
        if rc_match:
            try:
                returncode = int((rc_match.group(1) or "").strip())
            except ValueError:
                returncode = None

        event: Dict[str, Any] = {
            "ts": now_iso(),
            "action": "shell",
            "step": step_num,
            "target": target,
            "source": "mini_stdout",
        }
        if returncode is not None:
            event["exit_code"] = returncode
        if step_cost is not None:
            event["cost_usd"] = step_cost
        events.append(event)

    return events
