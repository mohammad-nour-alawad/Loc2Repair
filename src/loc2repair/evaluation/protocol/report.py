from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set


def complete_out_path(path: Path) -> Path:
    if path.suffix:
        return path.with_name(f"{path.stem}.complete{path.suffix}")
    return path.with_name(f"{path.name}.complete.json")


def localization_out_path(path: Path) -> Path:
    if path.suffix:
        return path.with_name(f"{path.stem}.localization{path.suffix}")
    return path.with_name(f"{path.name}.localization.json")


def round_floats(payload: Any) -> Any:
    if isinstance(payload, float):
        return round(payload, 2)
    if isinstance(payload, list):
        return [round_floats(item) for item in payload]
    if isinstance(payload, dict):
        return {key: round_floats(value) for key, value in payload.items()}
    return payload


def _is_arm_metrics_dict(payload: Dict[str, Any]) -> bool:
    return {"total_instances", "avg_elapsed_sec", "avg_total_tokens", "avg_cost_usd"}.issubset(payload.keys())


def _is_paired_metrics_dict(payload: Dict[str, Any]) -> bool:
    return {"left", "right", "delta_resolved_rate", "delta_avg_elapsed_sec", "delta_avg_total_tokens"}.issubset(
        payload.keys()
    )


def _group_break_keys(payload: Dict[str, Any]) -> Set[str]:
    if _is_arm_metrics_dict(payload):
        return {"error_rate", "avg_elapsed_sec", "avg_repair_agent_steps", "avg_repair_total_tokens"}
    if _is_paired_metrics_dict(payload):
        return {
            "mcnemar_like",
            "delta_avg_elapsed_sec",
            "delta_avg_repair_agent_steps",
            "delta_avg_repair_total_tokens",
        }
    return set()


def _pretty_json_lines(value: Any, *, indent: int = 0, ensure_ascii: bool = True) -> List[str]:
    pad = " " * indent
    if isinstance(value, dict):
        if not value:
            return [pad + "{}"]
        lines: List[str] = [pad + "{"]
        items = list(value.items())
        breaks = _group_break_keys(value)
        for idx, (key, item) in enumerate(items):
            is_last = idx == len(items) - 1
            key_json = json.dumps(key, ensure_ascii=ensure_ascii)
            child_lines = _pretty_json_lines(item, indent=indent + 2, ensure_ascii=ensure_ascii)
            if len(child_lines) == 1:
                line = f"{' ' * (indent + 2)}{key_json}: {child_lines[0].lstrip()}"
                if not is_last:
                    line += ","
                lines.append(line)
            else:
                lines.append(f"{' ' * (indent + 2)}{key_json}: {child_lines[0].lstrip()}")
                lines.extend(child_lines[1:])
                if not is_last:
                    lines[-1] += ","

            if key in breaks and not is_last:
                lines.append("")
        lines.append(pad + "}")
        return lines

    if isinstance(value, list):
        if not value:
            return [pad + "[]"]
        lines = [pad + "["]
        for idx, item in enumerate(value):
            is_last = idx == len(value) - 1
            child_lines = _pretty_json_lines(item, indent=indent + 2, ensure_ascii=ensure_ascii)
            if len(child_lines) == 1:
                line = child_lines[0]
                if not is_last:
                    line += ","
                lines.append(line)
            else:
                lines.extend(child_lines)
                if not is_last:
                    lines[-1] += ","
        lines.append(pad + "]")
        return lines

    return [pad + json.dumps(value, ensure_ascii=ensure_ascii)]


def pretty_json_dumps(value: Any, *, ensure_ascii: bool = True) -> str:
    return "\n".join(_pretty_json_lines(value, indent=0, ensure_ascii=ensure_ascii))
