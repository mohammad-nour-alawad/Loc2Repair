from __future__ import annotations

import re
from typing import Dict, List

_USAGE_PATTERNS = {
    "input_tokens": [
        re.compile(r"\binput_tokens\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        re.compile(r"\bprompt_tokens\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    ],
    "output_tokens": [
        re.compile(r"\boutput_tokens\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        re.compile(r"\bcompletion_tokens\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    ],
    "total_tokens": [
        re.compile(r"\btotal_tokens\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    ],
    "cost_usd": [
        re.compile(r"\bcost(?:_usd)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
        re.compile(r"\$\s*([0-9]+(?:\.[0-9]+)?)"),
    ],
    "agent_steps": [
        re.compile(r"\bagent_steps\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    ],
}


def extract_usage_from_text(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not text:
        return out

    for key, patterns in _USAGE_PATTERNS.items():
        for pattern in patterns:
            matches = list(pattern.finditer(text))
            if not matches:
                continue
            try:
                out[key] = float(matches[-1].group(1))
                break
            except (ValueError, IndexError):
                continue

    if "agent_steps" not in out:
        step_nums: List[int] = []
        for match in re.finditer(r"mini-swe-agent\s*\(step\s+(\d+)\s*,", text, flags=re.IGNORECASE):
            try:
                step_nums.append(int((match.group(1) or "").strip()))
            except (ValueError, TypeError):
                continue
        if step_nums:
            out["agent_steps"] = float(max(step_nums))

    if "total_tokens" not in out and "input_tokens" in out and "output_tokens" in out:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]
    return out


def merge_usage(*items: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        for key, value in item.items():
            if not isinstance(value, (int, float)):
                continue
            out[key] = out.get(key, 0.0) + float(value)
    return out
