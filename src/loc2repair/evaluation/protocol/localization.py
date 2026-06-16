from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List

from loc2repair.utils.text import safe_string_list, safe_text

from .usage import avg, extract_stage_usage, extract_usage, to_float


def _file_scores(predicted_files: List[str], gold_files: List[str]) -> Dict[str, float]:
    predicted_set = set(predicted_files)
    gold_set = set(gold_files)
    true_positive = len(predicted_set & gold_set)
    false_positive = len(predicted_set - gold_set)
    false_negative = len(gold_set - predicted_set)
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": float(true_positive),
        "fp": float(false_positive),
        "fn": float(false_negative),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact": 1.0 if predicted_set == gold_set else 0.0,
    }


def _micro_file_scores(scores: Iterable[Dict[str, float]]) -> Dict[str, float]:
    true_positive = sum(score.get("tp", 0.0) for score in scores)
    false_positive = sum(score.get("fp", 0.0) for score in scores)
    false_negative = sum(score.get("fn", 0.0) for score in scores)
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _hit_at_k(predicted_files: List[str], gold_files: List[str], k: int) -> float:
    if k <= 0:
        return 0.0
    gold_set = set(gold_files)
    if not gold_set:
        return 0.0
    return 1.0 if any(path in gold_set for path in predicted_files[:k]) else 0.0


def _reciprocal_rank(predicted_files: List[str], gold_files: List[str]) -> float:
    gold_set = set(gold_files)
    if not gold_set:
        return 0.0
    for index, path in enumerate(predicted_files, start=1):
        if path in gold_set:
            return 1.0 / index
    return 0.0


def _is_localization_error(row: Dict[str, Any]) -> bool:
    status = safe_text(row.get("localization_status")).lower()
    if not status:
        status = safe_text(row.get("status")).lower()
    if status and status not in {"ok", "skipped"}:
        return True
    error = safe_text(row.get("localization_error"))
    if not error:
        error = safe_text(row.get("error"))
    return bool(error)


def evaluate_localization_arm(
    rows: Dict[str, Dict[str, Any]],
    labels: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    scores: List[Dict[str, float]] = []
    hit_1_scores: List[float] = []
    hit_3_scores: List[float] = []
    hit_5_scores: List[float] = []
    mrr_scores: List[float] = []
    elapsed_scores: List[float] = []
    steps_scores: List[float] = []
    input_token_scores: List[float] = []
    output_token_scores: List[float] = []
    total_token_scores: List[float] = []
    cost_scores: List[float] = []

    non_empty_predictions = 0
    missing_label_rows = 0
    localization_status_counts: Counter[str] = Counter()
    localization_error_rows = 0

    for instance_id, row in rows.items():
        localization_status = safe_text(row.get("localization_status")).lower()
        if not localization_status:
            localization_status = safe_text(row.get("status")).lower()
        localization_status = localization_status or "missing"
        localization_status_counts[localization_status] += 1
        if _is_localization_error(row):
            localization_error_rows += 1

        label = labels.get(instance_id)
        if label is None:
            missing_label_rows += 1
            continue

        gold_files = safe_string_list(label.get("gold_files"))
        predicted_files = safe_string_list(row.get("localization_predicted_files"))
        if not predicted_files:
            predicted_files = safe_string_list(row.get("predicted_files"))
        if predicted_files:
            non_empty_predictions += 1

        scores.append(_file_scores(predicted_files, gold_files))
        hit_1_scores.append(_hit_at_k(predicted_files, gold_files, 1))
        hit_3_scores.append(_hit_at_k(predicted_files, gold_files, 3))
        hit_5_scores.append(_hit_at_k(predicted_files, gold_files, 5))
        mrr_scores.append(_reciprocal_rank(predicted_files, gold_files))

        elapsed = to_float(row.get("localization_elapsed_sec"))
        if elapsed is None:
            elapsed = to_float(row.get("localization_stage_elapsed_sec"))
        if elapsed is None:
            elapsed = to_float(row.get("elapsed_sec"))
        if elapsed is not None:
            elapsed_scores.append(elapsed)

        usage = extract_stage_usage(row, "localization")
        if not usage:
            usage = extract_usage(row)
        agent_steps = to_float(usage.get("agent_steps"))
        input_tokens = to_float(usage.get("input_tokens"))
        output_tokens = to_float(usage.get("output_tokens"))
        total_tokens = to_float(usage.get("total_tokens"))
        cost_usd = to_float(usage.get("cost_usd"))

        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

        if agent_steps is not None:
            steps_scores.append(agent_steps)
        if input_tokens is not None:
            input_token_scores.append(input_tokens)
        if output_tokens is not None:
            output_token_scores.append(output_tokens)
        if total_tokens is not None:
            total_token_scores.append(total_tokens)
        if cost_usd is not None:
            cost_scores.append(cost_usd)

    micro = _micro_file_scores(scores)
    attempted_rows = len(rows)
    instances_scored = len(scores)

    return {
        "instances_scored": instances_scored,
        "missing_label_rows": missing_label_rows,
        "attempted_rows": attempted_rows,
        "localization_error_rows": localization_error_rows,
        "localization_error_rate": (localization_error_rows / attempted_rows) if attempted_rows else 0.0,
        "localization_status_counts": dict(sorted(localization_status_counts.items())),
        "prediction_non_empty_rate": (non_empty_predictions / instances_scored) if instances_scored else 0.0,
        "precision": avg(score["precision"] for score in scores),
        "recall": avg(score["recall"] for score in scores),
        "f1": avg(score["f1"] for score in scores),
        "exact_match": avg(score["exact"] for score in scores),
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "hit_at_1": avg(hit_1_scores),
        "hit_at_3": avg(hit_3_scores),
        "hit_at_5": avg(hit_5_scores),
        "mrr": avg(mrr_scores),
        "avg_elapsed_sec": avg(elapsed_scores),
        "usage_instances": max(
            len(total_token_scores),
            len(input_token_scores),
            len(output_token_scores),
            len(steps_scores),
        ),
        "avg_agent_steps": avg(steps_scores),
        "avg_input_tokens": avg(input_token_scores),
        "avg_output_tokens": avg(output_token_scores),
        "avg_total_tokens": avg(total_token_scores),
        "cost_instances": len(cost_scores),
        "avg_cost_usd": avg(cost_scores),
    }


def build_localization_summary(
    arm_rows: Dict[str, Dict[str, Dict[str, Any]]],
    labels: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    summaries: Dict[str, Dict[str, Any]] = {}
    for arm_name, rows in arm_rows.items():
        if arm_name != "localized" and not arm_name.endswith("_loc"):
            continue
        summaries[arm_name] = evaluate_localization_arm(rows, labels)
    return {
        "arms": summaries,
    }
