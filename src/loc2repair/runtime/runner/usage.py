from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from loc2repair.utils.io import write_json
from loc2repair.utils.text import safe_text
from loc2repair.utils.usage import merge_usage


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


def _merge_usage_max(base: Dict[str, float], update: Dict[str, float]) -> Dict[str, float]:
    if not update:
        return base
    out = dict(base)
    for key, value in update.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        value_f = float(value)
        if key in out:
            out[key] = max(out[key], value_f)
        else:
            out[key] = value_f
    return out


def _fill_usage_missing(base: Dict[str, float], update: Dict[str, float]) -> Dict[str, float]:
    if not update:
        return base
    out = dict(base)
    for key, value in update.items():
        existing = to_float(out.get(key))
        if existing in {None, 0.0}:
            out[key] = float(value)
    return out


def _extract_usage_block(payload: Any) -> Dict[str, float]:
    if not isinstance(payload, dict):
        return {}

    out: Dict[str, float] = {}

    input_tokens = to_float(payload.get("prompt_tokens"))
    if input_tokens is None:
        input_tokens = to_float(payload.get("input_tokens"))
    if input_tokens is not None:
        out["input_tokens"] = input_tokens

    output_tokens = to_float(payload.get("completion_tokens"))
    if output_tokens is None:
        output_tokens = to_float(payload.get("output_tokens"))
    if output_tokens is not None:
        out["output_tokens"] = output_tokens

    total_tokens = to_float(payload.get("total_tokens"))
    if total_tokens is not None:
        out["total_tokens"] = total_tokens
    elif "input_tokens" in out and "output_tokens" in out:
        out["total_tokens"] = out["input_tokens"] + out["output_tokens"]

    cost_usd = to_float(payload.get("cost_usd"))
    if cost_usd is not None:
        out["cost_usd"] = cost_usd

    agent_steps = to_float(payload.get("agent_steps"))
    if agent_steps is not None:
        out["agent_steps"] = agent_steps

    return out


def _extract_usage_from_payload(payload: Any) -> Dict[str, float]:
    if not isinstance(payload, dict):
        return {}

    out: Dict[str, float] = {}

    info = payload.get("info")
    if isinstance(info, dict):
        model_stats = info.get("model_stats")
        if isinstance(model_stats, dict):
            cost = to_float(model_stats.get("instance_cost"))
            if cost is not None:
                out["cost_usd"] = cost

            api_calls = to_float(model_stats.get("api_calls"))
            if api_calls is not None:
                out["agent_steps"] = api_calls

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
            usage = _extract_usage_block(response.get("usage"))
            if usage:
                message_usage = merge_usage(message_usage, usage)
        out = _fill_usage_missing(out, message_usage)

    usage_obj = payload.get("usage")
    if isinstance(usage_obj, dict):
        out = _fill_usage_missing(out, _extract_usage_block(usage_obj))
    out = _fill_usage_missing(out, _extract_usage_block(payload))

    if "total_tokens" not in out:
        input_tokens = to_float(out.get("input_tokens"))
        output_tokens = to_float(out.get("output_tokens"))
        if input_tokens is not None and output_tokens is not None:
            out["total_tokens"] = input_tokens + output_tokens

    return {k: float(v) for k, v in out.items() if to_float(v) is not None}


def _discover_workspace_usage_paths(workspace: Optional[Path]) -> List[Path]:
    if workspace is None:
        return []
    try:
        root = workspace.resolve()
    except OSError:
        return []
    if not root.exists() or not root.is_dir():
        return []

    out: List[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen:
            return
        if not resolved.exists() or not resolved.is_file():
            return
        seen.add(resolved)
        out.append(resolved)

    # mini-swe-agent often stores trajectories under config/cache in HOME.
    search_roots = (
        root / ".config" / "mini-swe-agent",
        root / ".mini-swe-agent",
        root / ".cache" / "mini-swe-agent",
        root / ".sandbox_home" / ".config" / "mini-swe-agent",
        root / ".sandbox_home" / ".mini-swe-agent",
        root / ".sandbox_home" / ".cache" / "mini-swe-agent",
    )
    for base in search_roots:
        if not base.exists() or not base.is_dir():
            continue
        try:
            for path in base.rglob("*.traj.json"):
                _add(path)
        except OSError:
            continue

    return out


def _load_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _is_traj_path(path: Path) -> bool:
    return path.name.lower().endswith(".traj.json")


def capture_workspace_traj_state(workspace: Optional[Path]) -> Dict[Path, int]:
    out: Dict[Path, int] = {}
    for path in _discover_workspace_usage_paths(workspace):
        if not _is_traj_path(path):
            continue
        try:
            resolved = path.resolve()
            out[resolved] = resolved.stat().st_mtime_ns
        except OSError:
            continue
    return out


def _select_stage_trajectory_path(before: Dict[Path, int], after: Dict[Path, int]) -> Optional[Path]:
    if not after:
        return None
    changed = [(path, mtime) for path, mtime in after.items() if before.get(path) != mtime]
    pool = changed or list(after.items())
    if not pool:
        return None
    pool.sort(key=lambda item: (item[1], str(item[0])))
    return pool[-1][0]


def persist_stage_trajectory(
    *,
    before_state: Dict[Path, int],
    workspace: Optional[Path],
    out_path: Path,
) -> None:
    after_state = capture_workspace_traj_state(workspace)
    selected = _select_stage_trajectory_path(before_state, after_state)
    if selected is None:
        return
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(selected, out_path)
    except OSError:
        return


def parse_usage(*, usage_paths: Optional[List[Path]] = None, workspace: Optional[Path] = None) -> Dict[str, float]:
    usage: Dict[str, float] = {}
    combined_paths: List[Path] = []
    seen_paths: set[Path] = set()
    for path in usage_paths or []:
        if not path.exists():
            continue
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        combined_paths.append(path)

    if not combined_paths:
        for path in _discover_workspace_usage_paths(workspace):
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            combined_paths.append(path)

    trajectory_paths = [path for path in combined_paths if _is_traj_path(path)]
    fallback_paths = [path for path in combined_paths if not _is_traj_path(path)]

    for path in trajectory_paths:
        payload = _load_json_file(path)
        if payload is None:
            continue
        usage = _merge_usage_max(usage, _extract_usage_from_payload(payload))

    # Keep compatibility with existing trace outputs while prioritizing mini
    # trajectory files when available.
    for path in fallback_paths:
        payload = _load_json_file(path)
        if payload is None:
            continue
        usage = _fill_usage_missing(usage, _extract_usage_from_payload(payload))

    if "total_tokens" not in usage:
        input_tokens = to_float(usage.get("input_tokens"))
        output_tokens = to_float(usage.get("output_tokens"))
        if input_tokens is not None and output_tokens is not None:
            usage["total_tokens"] = input_tokens + output_tokens

    return {k: float(v) for k, v in usage.items() if to_float(v) is not None}


def safe_usage_dict(value: Any) -> Dict[str, float]:
    if not isinstance(value, dict):
        return {}
    out: Dict[str, float] = {}
    for key, raw in value.items():
        num = to_float(raw)
        if num is None:
            continue
        out[safe_text(key)] = float(num)
    return out


def safe_float_or_zero(value: Any) -> float:
    num = to_float(value)
    if num is None:
        return 0.0
    return float(num)


def fill_usage_zero_or_missing(base: Dict[str, float], update: Dict[str, float]) -> Dict[str, float]:
    if not update:
        return base
    out = dict(base)
    for key, value in update.items():
        current = to_float(out.get(key))
        if current in {None, 0.0}:
            out[key] = float(value)
    if "total_tokens" not in out:
        input_tokens = to_float(out.get("input_tokens"))
        output_tokens = to_float(out.get("output_tokens"))
        if input_tokens is not None and output_tokens is not None:
            out["total_tokens"] = input_tokens + output_tokens
    return out


def usage_complete(usage: Dict[str, float], *, require_cost: bool = False) -> bool:
    total_tokens = to_float(usage.get("total_tokens"))
    agent_steps = to_float(usage.get("agent_steps"))
    if total_tokens is None or agent_steps is None:
        return False
    if require_cost and to_float(usage.get("cost_usd")) is None:
        return False
    return True


def backfill_result_usage(result_path: Path) -> bool:
    if not result_path.exists():
        return False
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False

    run_dir = result_path.parent
    inferred_loc = parse_usage(
        usage_paths=[run_dir / "localization.traj.json"],
    )
    inferred_repair = parse_usage(
        usage_paths=[run_dir / "repair.traj.json"],
    )

    existing_loc = safe_usage_dict(payload.get("localization_usage"))
    existing_repair = safe_usage_dict(payload.get("repair_usage"))
    existing_total = safe_usage_dict(payload.get("usage"))

    merged_loc = fill_usage_zero_or_missing(existing_loc, inferred_loc)
    merged_repair = fill_usage_zero_or_missing(existing_repair, inferred_repair)
    merged_total = fill_usage_zero_or_missing(existing_total, merge_usage(merged_loc, merged_repair))

    loc_status = safe_text(payload.get("localization_status")).lower()
    localization_usage_complete = (loc_status == "skipped") or usage_complete(merged_loc, require_cost=False)
    repair_usage_complete = usage_complete(merged_repair, require_cost=False)
    usage_complete_flag = usage_complete(merged_total, require_cost=False)

    changed = (
        merged_loc != existing_loc
        or merged_repair != existing_repair
        or merged_total != existing_total
        or bool(payload.get("localization_usage_complete")) != localization_usage_complete
        or bool(payload.get("repair_usage_complete")) != repair_usage_complete
        or bool(payload.get("usage_complete")) != usage_complete_flag
    )
    if not changed:
        return False

    payload["localization_usage"] = merged_loc
    payload["repair_usage"] = merged_repair
    payload["usage"] = merged_total
    payload["localization_usage_complete"] = localization_usage_complete
    payload["repair_usage_complete"] = repair_usage_complete
    payload["usage_complete"] = usage_complete_flag
    write_json(result_path, payload)
    return True
