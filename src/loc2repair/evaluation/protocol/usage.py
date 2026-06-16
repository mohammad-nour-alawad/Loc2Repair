from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from loc2repair.utils.io import read_json
from loc2repair.utils.text import safe_text


def avg(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def to_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def normalize_usage_dict(raw: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}

    input_tokens = to_float(raw.get("input_tokens"))
    if input_tokens is None:
        input_tokens = to_float(raw.get("prompt_tokens"))
    if input_tokens is not None:
        out["input_tokens"] = input_tokens

    output_tokens = to_float(raw.get("output_tokens"))
    if output_tokens is None:
        output_tokens = to_float(raw.get("completion_tokens"))
    if output_tokens is not None:
        out["output_tokens"] = output_tokens

    total_tokens = to_float(raw.get("total_tokens"))
    if total_tokens is not None:
        out["total_tokens"] = total_tokens
    elif "input_tokens" in out and "output_tokens" in out:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]

    cost = to_float(raw.get("cost_usd"))
    if cost is not None:
        out["cost_usd"] = cost

    agent_steps = to_float(raw.get("agent_steps"))
    if agent_steps is not None:
        out["agent_steps"] = agent_steps

    return out


def fill_missing_usage(existing: Dict[str, float], *sources: Dict[str, float]) -> Dict[str, float]:
    out = dict(existing)
    for source in sources:
        for metric, value in source.items():
            if metric not in out or to_float(out.get(metric)) in {None, 0.0}:
                out[metric] = value
    if "total_tokens" not in out and "input_tokens" in out and "output_tokens" in out:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]
    return out


def sum_usage(*sources: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for source in sources:
        for metric, value in source.items():
            out[metric] = out.get(metric, 0.0) + value
    return out


def enforce_stage_usage_floor(total_usage: Dict[str, float], stage_sum_usage: Dict[str, float]) -> Dict[str, float]:
    if not stage_sum_usage:
        return total_usage
    out = dict(total_usage)
    for metric, stage_value in stage_sum_usage.items():
        current = to_float(out.get(metric))
        if current is None or current < stage_value:
            out[metric] = stage_value
    if "total_tokens" not in out and "input_tokens" in out and "output_tokens" in out:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]
    return out


def extract_stage_usage(row: Dict[str, Any], stage: str) -> Dict[str, float]:
    key = f"{stage}_usage"
    candidate = row.get(key)
    if isinstance(candidate, dict):
        return normalize_usage_dict(candidate)
    return {}


def _extract_usage_from_traj_payload(payload: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}

    info = payload.get("info")
    if isinstance(info, dict):
        model_stats = info.get("model_stats")
        if isinstance(model_stats, dict):
            cost = to_float(model_stats.get("instance_cost"))
            if cost is not None:
                out["cost_usd"] = cost
            agent_steps = to_float(model_stats.get("api_calls"))
            if agent_steps is not None:
                out["agent_steps"] = agent_steps

    messages = payload.get("messages")
    if isinstance(messages, list):
        message_usage: Dict[str, float] = {}
        for message in messages:
            if not isinstance(message, dict):
                continue
            extra = message.get("extra")
            if not isinstance(extra, dict):
                continue
            response = extra.get("response")
            if not isinstance(response, dict):
                continue
            usage_dict = response.get("usage")
            if not isinstance(usage_dict, dict):
                continue
            message_usage = sum_usage(message_usage, normalize_usage_dict(usage_dict))
        out = fill_missing_usage(out, message_usage)

    usage_dict = payload.get("usage")
    if isinstance(usage_dict, dict):
        out = fill_missing_usage(out, normalize_usage_dict(usage_dict))
    out = fill_missing_usage(out, normalize_usage_dict(payload))
    return out


def _extract_usage_from_trace(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(payload, dict):
        return {}

    return _extract_usage_from_traj_payload(payload)


def inject_usage_backfill(row: Dict[str, Any], runs_dir: Path) -> Dict[str, Any]:
    instance_id = safe_text(row.get("instance_id"))
    if not instance_id or not runs_dir.exists():
        return row

    run_dir = runs_dir / instance_id
    if not run_dir.exists() or not run_dir.is_dir():
        return row

    existing_total = extract_usage(row)
    existing_loc = extract_stage_usage(row, "localization")
    existing_repair = extract_stage_usage(row, "repair")

    result_total: Dict[str, float] = {}
    result_loc: Dict[str, float] = {}
    result_repair: Dict[str, float] = {}
    result_path = run_dir / "result.json"
    if result_path.exists():
        try:
            payload = read_json(result_path)
            if isinstance(payload, dict):
                result_total = extract_usage(payload)
                result_loc = extract_stage_usage(payload, "localization")
                result_repair = extract_stage_usage(payload, "repair")
        except Exception:  # noqa: BLE001
            result_total = {}
            result_loc = {}
            result_repair = {}

    trace_loc = _extract_usage_from_trace(run_dir / "localization.traj.json")
    trace_repair = _extract_usage_from_trace(run_dir / "repair.traj.json")

    merged_loc = fill_missing_usage(existing_loc, result_loc, trace_loc)
    merged_repair = fill_missing_usage(existing_repair, result_repair, trace_repair)
    staged_total = sum_usage(merged_loc, merged_repair)
    merged_total = fill_missing_usage(existing_total, result_total, staged_total)
    merged_total = enforce_stage_usage_floor(merged_total, staged_total)

    if not merged_total and not merged_loc and not merged_repair:
        return row

    row_out = dict(row)
    if merged_loc:
        row_out["localization_usage"] = merged_loc
    if merged_repair:
        row_out["repair_usage"] = merged_repair
    if merged_total:
        row_out["usage"] = merged_total
    return row_out


def extract_usage(row: Dict[str, Any]) -> Dict[str, float]:
    # Prefer aggregate usage if present to avoid double counting.
    primary_usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    out = normalize_usage_dict(primary_usage)
    if out:
        return out

    # Fallback for older/alternative row schemas with stage-level usage only.
    stage_usage = {}
    for key in ("localization_usage", "repair_usage"):
        candidate = row.get(key)
        if not isinstance(candidate, dict):
            continue
        normalized = normalize_usage_dict(candidate)
        for metric, value in normalized.items():
            stage_usage[metric] = stage_usage.get(metric, 0.0) + value
    if stage_usage:
        if "total_tokens" not in stage_usage and "input_tokens" in stage_usage and "output_tokens" in stage_usage:
            stage_usage["total_tokens"] = stage_usage["input_tokens"] + stage_usage["output_tokens"]
        return stage_usage

    # Last fallback: allow flat usage fields directly on the row.
    return normalize_usage_dict(row)
