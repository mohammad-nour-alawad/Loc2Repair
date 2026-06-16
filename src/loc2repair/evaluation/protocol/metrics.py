from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from loc2repair.utils.text import safe_text

from .usage import avg, extract_stage_usage, extract_usage, to_float


def arm_ids(rows: Dict[str, Dict[str, Any]], labels: Dict[str, Dict[str, Any]]) -> List[str]:
    return sorted(set(rows.keys()) & set(labels.keys()))


def _metric_present(usage: Dict[str, float], key: str) -> bool:
    return to_float(usage.get(key)) is not None


def _is_localized_arm(arm_name: str) -> bool:
    return arm_name == "localized" or arm_name.endswith("_loc")


def _arm_requires_cost(arm_name: str, rows: Dict[str, Dict[str, Any]], labels: Dict[str, Dict[str, Any]]) -> bool:
    for iid in arm_ids(rows, labels):
        row = rows[iid]
        usage = extract_usage(row)
        if _metric_present(usage, "cost_usd"):
            return True
        if _is_localized_arm(arm_name):
            loc_usage = extract_stage_usage(row, "localization")
            rep_usage = extract_stage_usage(row, "repair")
            if _metric_present(loc_usage, "cost_usd") or _metric_present(rep_usage, "cost_usd"):
                return True
    return False


def _missing_complete_requirements(
    arm_name: str,
    row: Dict[str, Any],
    *,
    require_cost: bool,
) -> List[str]:
    missing: List[str] = []

    status = safe_text(row.get("status")).lower()
    if status == "timeout":
        missing.append("status_not_timeout")

    localization_status = safe_text(row.get("localization_status")).lower()
    if localization_status == "timeout":
        missing.append("localization_status_not_timeout")

    if not isinstance(row.get("resolved"), bool):
        missing.append("resolved")
    if to_float(row.get("elapsed_sec")) is None:
        missing.append("elapsed_sec")

    usage = extract_usage(row)
    if not _metric_present(usage, "total_tokens"):
        missing.append("usage.total_tokens")
    if not _metric_present(usage, "agent_steps"):
        missing.append("usage.agent_steps")
    if require_cost and not _metric_present(usage, "cost_usd"):
        missing.append("usage.cost_usd")

    if _is_localized_arm(arm_name):
        loc_usage = extract_stage_usage(row, "localization")
        rep_usage = extract_stage_usage(row, "repair")
        if not _metric_present(loc_usage, "total_tokens"):
            missing.append("localization_usage.total_tokens")
        if not _metric_present(rep_usage, "total_tokens"):
            missing.append("repair_usage.total_tokens")
        if not _metric_present(loc_usage, "agent_steps"):
            missing.append("localization_usage.agent_steps")
        if not _metric_present(rep_usage, "agent_steps"):
            missing.append("repair_usage.agent_steps")
        if require_cost and not _metric_present(loc_usage, "cost_usd"):
            missing.append("localization_usage.cost_usd")
        if require_cost and not _metric_present(rep_usage, "cost_usd"):
            missing.append("repair_usage.cost_usd")

    return missing


def _filter_rows_by_ids(rows: Dict[str, Dict[str, Any]], ids: Set[str]) -> Dict[str, Dict[str, Any]]:
    return {iid: row for iid, row in rows.items() if iid in ids}


def complete_rows_and_coverage(
    arm_name: str,
    rows: Dict[str, Dict[str, Any]],
    labels: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    ids = arm_ids(rows, labels)
    require_cost = _arm_requires_cost(arm_name, rows, labels)
    missing_counter: Counter[str] = Counter()
    complete_ids: Set[str] = set()

    for iid in ids:
        missing = _missing_complete_requirements(arm_name, rows[iid], require_cost=require_cost)
        if not missing:
            complete_ids.add(iid)
            continue
        missing_counter.update(missing)

    return (
        _filter_rows_by_ids(rows, complete_ids),
        {
            "criteria": {
                "require_cost_usd": require_cost,
                "arm_specific_requirements": (
                    ["usage.total_tokens", "usage.agent_steps", "elapsed_sec", "resolved"]
                    + (["usage.cost_usd"] if require_cost else [])
                    + (
                        [
                            "localization_usage.total_tokens",
                            "repair_usage.total_tokens",
                            "localization_usage.agent_steps",
                            "repair_usage.agent_steps",
                        ]
                        + (
                            ["localization_usage.cost_usd", "repair_usage.cost_usd"] if require_cost else []
                        )
                        if _is_localized_arm(arm_name)
                        else []
                    )
                ),
            },
            "total_instances": len(ids),
            "complete_instances": len(complete_ids),
            "complete_rate": (len(complete_ids) / len(ids)) if ids else 0.0,
            "missing_requirement_counts": dict(sorted(missing_counter.items())),
        },
    )


def arm_summary(
    rows: Dict[str, Dict[str, Any]],
    labels: Dict[str, Dict[str, Any]],
    *,
    resolved_rows: Optional[Dict[str, Dict[str, Any]]] = None,
    resolved_denominator_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    ids = arm_ids(rows, labels)
    elapsed: List[float] = []
    tokens: List[float] = []
    costs: List[float] = []
    agent_steps: List[float] = []
    loc_tokens: List[float] = []
    loc_costs: List[float] = []
    loc_steps: List[float] = []
    rep_tokens: List[float] = []
    rep_costs: List[float] = []
    rep_steps: List[float] = []
    errors = 0

    for iid in ids:
        row = rows[iid]

        status = safe_text(row.get("status"))
        if status and status not in {"ok"}:
            errors += 1

        elapsed_v = to_float(row.get("elapsed_sec"))
        if elapsed_v is not None:
            elapsed.append(elapsed_v)

        usage = extract_usage(row)
        if "total_tokens" in usage:
            tokens.append(usage["total_tokens"])
        if "cost_usd" in usage:
            costs.append(usage["cost_usd"])
        if "agent_steps" in usage:
            agent_steps.append(usage["agent_steps"])

        loc_usage = extract_stage_usage(row, "localization")
        if "total_tokens" in loc_usage:
            loc_tokens.append(loc_usage["total_tokens"])
        if "cost_usd" in loc_usage:
            loc_costs.append(loc_usage["cost_usd"])
        if "agent_steps" in loc_usage:
            loc_steps.append(loc_usage["agent_steps"])

        rep_usage = extract_stage_usage(row, "repair")
        if "total_tokens" in rep_usage:
            rep_tokens.append(rep_usage["total_tokens"])
        if "cost_usd" in rep_usage:
            rep_costs.append(rep_usage["cost_usd"])
        if "agent_steps" in rep_usage:
            rep_steps.append(rep_usage["agent_steps"])

    base_resolved_rows = resolved_rows if resolved_rows is not None else rows
    resolved_ids = sorted(set(base_resolved_rows.keys()) & set(labels.keys()))
    if resolved_denominator_ids is None:
        resolved_denominator = len(resolved_ids)
    else:
        resolved_denominator = len(set(resolved_denominator_ids) & set(labels.keys()))
    resolved_count = 0
    for iid in resolved_ids:
        if base_resolved_rows[iid].get("resolved") is True:
            resolved_count += 1
    resolved_rate = (resolved_count / resolved_denominator) if resolved_denominator else 0.0

    return {
        "total_instances": resolved_denominator,
        "instances_scored": len(ids),
        "resolved_count": resolved_count,
        "resolved_rate": resolved_rate,
        "error_rows": errors,
        "error_rate": (errors / len(ids)) if ids else 0.0,
        "avg_elapsed_sec": avg(elapsed),
        "avg_agent_steps": avg(agent_steps),
        "avg_localization_agent_steps": avg(loc_steps),
        "avg_repair_agent_steps": avg(rep_steps),
        "avg_total_tokens": avg(tokens),
        "avg_localization_total_tokens": avg(loc_tokens),
        "avg_repair_total_tokens": avg(rep_tokens),
        "avg_cost_usd": avg(costs),
        "avg_localization_cost_usd": avg(loc_costs),
        "avg_repair_cost_usd": avg(rep_costs),
    }


def paired_delta(
    left_name: str,
    left_rows: Dict[str, Dict[str, Any]],
    right_name: str,
    right_rows: Dict[str, Dict[str, Any]],
    labels: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    ids = sorted(set(left_rows.keys()) & set(right_rows.keys()) & set(labels.keys()))
    if not ids:
        return {
            "left": left_name,
            "right": right_name,
            "paired_instances": 0,
            "delta_resolved_rate": 0.0,
            "delta_avg_elapsed_sec": 0.0,
            "delta_avg_total_tokens": 0.0,
            "delta_avg_cost_usd": 0.0,
            "delta_avg_agent_steps": 0.0,
            "delta_avg_localization_total_tokens": 0.0,
            "delta_avg_localization_cost_usd": 0.0,
            "delta_avg_localization_agent_steps": 0.0,
            "delta_avg_repair_total_tokens": 0.0,
            "delta_avg_repair_cost_usd": 0.0,
            "delta_avg_repair_agent_steps": 0.0,
        }

    resolved_delta: List[float] = []
    elapsed_delta: List[float] = []
    token_delta: List[float] = []
    cost_delta: List[float] = []
    steps_delta: List[float] = []
    loc_token_delta: List[float] = []
    loc_cost_delta: List[float] = []
    loc_steps_delta: List[float] = []
    rep_token_delta: List[float] = []
    rep_cost_delta: List[float] = []
    rep_steps_delta: List[float] = []

    contingency = {
        "both_resolved": 0,
        "left_only_resolved": 0,
        "right_only_resolved": 0,
        "neither_resolved": 0,
    }

    for iid in ids:
        lrow = left_rows[iid]
        rrow = right_rows[iid]

        lres = lrow.get("resolved") is True
        rres = rrow.get("resolved") is True
        resolved_delta.append((1.0 if rres else 0.0) - (1.0 if lres else 0.0))
        if lres and rres:
            contingency["both_resolved"] += 1
        elif lres and not rres:
            contingency["left_only_resolved"] += 1
        elif not lres and rres:
            contingency["right_only_resolved"] += 1
        else:
            contingency["neither_resolved"] += 1

        le = to_float(lrow.get("elapsed_sec"))
        re = to_float(rrow.get("elapsed_sec"))
        if le is not None and re is not None:
            elapsed_delta.append(re - le)

        lu = extract_usage(lrow)
        ru = extract_usage(rrow)
        if "total_tokens" in lu and "total_tokens" in ru:
            token_delta.append(ru["total_tokens"] - lu["total_tokens"])
        if "cost_usd" in lu and "cost_usd" in ru:
            cost_delta.append(ru["cost_usd"] - lu["cost_usd"])
        if "agent_steps" in lu and "agent_steps" in ru:
            steps_delta.append(ru["agent_steps"] - lu["agent_steps"])

        llu = extract_stage_usage(lrow, "localization")
        rlu = extract_stage_usage(rrow, "localization")
        if "total_tokens" in llu and "total_tokens" in rlu:
            loc_token_delta.append(rlu["total_tokens"] - llu["total_tokens"])
        if "cost_usd" in llu and "cost_usd" in rlu:
            loc_cost_delta.append(rlu["cost_usd"] - llu["cost_usd"])
        if "agent_steps" in llu and "agent_steps" in rlu:
            loc_steps_delta.append(rlu["agent_steps"] - llu["agent_steps"])

        lru = extract_stage_usage(lrow, "repair")
        rru = extract_stage_usage(rrow, "repair")
        if "total_tokens" in lru and "total_tokens" in rru:
            rep_token_delta.append(rru["total_tokens"] - lru["total_tokens"])
        if "cost_usd" in lru and "cost_usd" in rru:
            rep_cost_delta.append(rru["cost_usd"] - lru["cost_usd"])
        if "agent_steps" in lru and "agent_steps" in rru:
            rep_steps_delta.append(rru["agent_steps"] - lru["agent_steps"])

    return {
        "left": left_name,
        "right": right_name,
        "paired_instances": len(ids),
        "delta_resolved_rate": avg(resolved_delta),
        "mcnemar_like": contingency,
        "delta_avg_elapsed_sec": avg(elapsed_delta),
        "delta_avg_agent_steps": avg(steps_delta),
        "delta_avg_localization_agent_steps": avg(loc_steps_delta),
        "delta_avg_repair_agent_steps": avg(rep_steps_delta),
        "delta_avg_total_tokens": avg(token_delta),
        "delta_avg_localization_total_tokens": avg(loc_token_delta),
        "delta_avg_repair_total_tokens": avg(rep_token_delta),
        "delta_avg_cost_usd": avg(cost_delta),
        "delta_avg_localization_cost_usd": avg(loc_cost_delta),
        "delta_avg_repair_cost_usd": avg(rep_cost_delta),
    }


def build_summary(
    arm_rows: Dict[str, Dict[str, Dict[str, Any]]],
    labels: Dict[str, Dict[str, Any]],
    *,
    resolved_rows_by_arm: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    arms: Dict[str, Dict[str, Any]] = {}
    for arm_name, rows in arm_rows.items():
        source_rows = (
            resolved_rows_by_arm.get(arm_name, rows)
            if resolved_rows_by_arm is not None
            else rows
        )
        denominator_ids = set(labels.keys())
        arms[arm_name] = arm_summary(
            rows,
            labels,
            resolved_rows=source_rows,
            resolved_denominator_ids=denominator_ids,
        )

    paired: Dict[str, Dict[str, Any]] = {}
    if "baseline" in arm_rows:
        for arm_name, rows in arm_rows.items():
            if arm_name == "baseline":
                continue
            paired[f"baseline_vs_{arm_name}"] = paired_delta(
                "baseline", arm_rows["baseline"], arm_name, rows, labels
            )
    if "gold_localized" in arm_rows:
        for arm_name, rows in arm_rows.items():
            if arm_name in {"baseline", "gold_localized"}:
                continue
            paired[f"{arm_name}_vs_gold_localized"] = paired_delta(
                arm_name, rows, "gold_localized", arm_rows["gold_localized"], labels
            )

    return {
        "arms": arms,
        "paired": paired,
    }
