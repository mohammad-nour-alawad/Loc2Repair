from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def extract_step_costs_from_text(text: str) -> List[float]:
    if not text.strip():
        return []
    costs: List[float] = []
    pattern = r"mini-swe-agent\s*\(step\s+\d+\s*,\s*\$([0-9]+(?:\.[0-9]+)?)\s*\)"
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        raw = (match.group(1) or "").strip()
        try:
            costs.append(float(raw))
        except ValueError:
            continue
    return costs


def _first_number(patterns: List[str], text: str) -> Optional[float]:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        raw = (match.group(1) or "").replace(",", "").strip()
        try:
            return float(raw)
        except ValueError:
            continue
    return None


def extract_usage_from_text(text: str) -> Dict[str, float]:
    if not text.strip():
        return {}
    prompt = _first_number([r"prompt[_ ]?tokens[^0-9]*([0-9]+)", r"input[_ ]?tokens[^0-9]*([0-9]+)"], text)
    completion = _first_number(
        [r"completion[_ ]?tokens[^0-9]*([0-9]+)", r"output[_ ]?tokens[^0-9]*([0-9]+)"], text
    )
    total = _first_number([r"total[_ ]?tokens[^0-9]*([0-9]+)"], text)
    cost = _first_number(
        [
            r'"cost_usd"\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)',
            r'"total_cost_usd"\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)',
            r"(?:cost[_ ]?usd|usd[_ ]?cost|total[_ ]?cost(?:[_ ]?usd)?|price)[^0-9$]*(?:usd|\$)\s*([0-9]+(?:\.[0-9]+)?)",
        ],
        text,
    )
    step_costs = extract_step_costs_from_text(text)
    if step_costs:
        cost = max(cost or 0.0, step_costs[-1])

    out: Dict[str, float] = {}
    if prompt is not None:
        out["input_tokens"] = prompt
    if completion is not None:
        out["output_tokens"] = completion
    if total is not None:
        out["total_tokens"] = total
    elif prompt is not None and completion is not None:
        out["total_tokens"] = prompt + completion
    if cost is not None:
        out["cost_usd"] = cost
    return out


def merge_usage(base: Dict[str, float], update: Dict[str, float]) -> Dict[str, float]:
    if not update:
        return base
    out = dict(base)
    for key, value in update.items():
        if key not in out:
            out[key] = value
        else:
            out[key] = max(out[key], value)
    return out


def _collect_numeric_fields(payload: Any, out: Dict[str, float]) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                key_l = key.lower()
                if key_l in {
                    "input_tokens",
                    "prompt_tokens",
                    "tokens_in",
                    "output_tokens",
                    "completion_tokens",
                    "tokens_out",
                    "total_tokens",
                    "tokens",
                    "cost_usd",
                    "total_cost_usd",
                }:
                    out[key_l] = float(value)
            else:
                _collect_numeric_fields(value, out)
    elif isinstance(payload, list):
        for item in payload:
            _collect_numeric_fields(item, out)


def extract_usage_from_trajectory(path: Path) -> Dict[str, float]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    raw: Dict[str, float] = {}
    _collect_numeric_fields(payload, raw)
    usage: Dict[str, float] = {}

    if "input_tokens" in raw:
        usage["input_tokens"] = raw["input_tokens"]
    elif "prompt_tokens" in raw:
        usage["input_tokens"] = raw["prompt_tokens"]
    elif "tokens_in" in raw:
        usage["input_tokens"] = raw["tokens_in"]

    if "output_tokens" in raw:
        usage["output_tokens"] = raw["output_tokens"]
    elif "completion_tokens" in raw:
        usage["output_tokens"] = raw["completion_tokens"]
    elif "tokens_out" in raw:
        usage["output_tokens"] = raw["tokens_out"]

    if "total_tokens" in raw:
        usage["total_tokens"] = raw["total_tokens"]
    elif "tokens" in raw:
        usage["total_tokens"] = raw["tokens"]
    elif "input_tokens" in usage and "output_tokens" in usage:
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]

    if "cost_usd" in raw:
        usage["cost_usd"] = raw["cost_usd"]
    elif "total_cost_usd" in raw:
        usage["cost_usd"] = raw["total_cost_usd"]
    return usage


def trajectory_path_from_logs(text: str) -> Optional[Path]:
    if not text.strip():
        return None
    match = re.search(r"Saved trajectory to ['\"]([^'\"]+\.traj\.json)['\"]", text)
    if not match:
        return None
    raw = (match.group(1) or "").strip()
    if not raw:
        return None
    return Path(raw)
