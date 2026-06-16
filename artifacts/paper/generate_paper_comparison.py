#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RUN_NAME_PATTERN = re.compile(r"^(?P<backbone>.+?)_vs_(?P<localizer>.+?)_sandboxed$")
LOCALIZER_ORDER = ("qwen4b", "gemma4e4b")
LOCALIZER_LABEL = {
    "qwen4b": "Qwen4B",
    "gemma4e4b": "Gemma4E4B",
}
LOCALIZATION_TIMEOUT_LIMIT = {
    "qwen4b": "90s",
    "gemma4e4b": "180s",
}
BACKBONE_LABEL = {
    "gemma4_26b_a4b_it": "Gemma4",
    "glm47": "GLM-4.7",
    "qwen35a3b": "Qwen3.5",
}
Z_95 = 1.959963984540054

PRIMARY_COMPARISONS = (
    ("baseline_to_localized_qwen4b", "Baseline", "Localized (Qwen4B)", "qwen4b"),
    ("baseline_to_localized_gemma4e4b", "Baseline", "Localized (Gemma4E4B)", "gemma4e4b"),
    ("baseline_to_gold", "Baseline", "Gold Localized", "gold"),
)
PAPER_COMPARISON_LABEL = {
    "baseline_to_localized_qwen4b": "Pred-Qwen4B",
    "baseline_to_localized_gemma4e4b": "Pred-Gemma4E4B",
    "baseline_to_gold": "Gold",
}

@dataclass(frozen=True)
class RunSummary:
    name: str
    path: Path
    run_dir: Path
    backbone: str
    localizer: str
    payload: dict[str, Any]
    localization_path: Path | None
    localization_payload: dict[str, Any]


@dataclass
class PairStats:
    backbone: str
    backbone_label: str
    comparison_key: str
    comparison_label: str
    n: int
    left_resolved: int
    right_resolved: int
    b_left_only: int
    c_right_only: int
    delta_rate: float
    ci_low: float
    ci_high: float
    p_raw: float


@dataclass
class EfficiencyStats:
    backbone: str
    comparison_key: str
    delta_time_mean: float | None
    p_time: float | None
    delta_input_tokens_mean: float | None
    p_input_tokens: float | None
    delta_output_tokens_mean: float | None
    p_output_tokens: float | None


@dataclass(frozen=True)
class InstanceMetrics:
    elapsed_sec: float | None
    input_tokens: float | None
    output_tokens: float | None


@dataclass(frozen=True)
class TokenBreakdown:
    input_tokens: float | None = None
    output_tokens: float | None = None
    total_tokens: float | None = None


@dataclass(frozen=True)
class ArmTokenSummary:
    localization: TokenBreakdown
    repair: TokenBreakdown


def discover_summary_paths(runs_root: Path) -> list[Path]:
    return sorted(path for path in runs_root.rglob("eval.summary.complete.json") if path.is_file())


def normalize_localizer(localizer: str) -> str:
    cleaned = localizer.strip().lower()
    if cleaned.endswith("_loc"):
        cleaned = cleaned[: -len("_loc")]
    return cleaned


def parse_run_name(name: str) -> tuple[str, str] | None:
    match = RUN_NAME_PATTERN.match(name.strip())
    if not match:
        return None
    return (match.group("backbone"), normalize_localizer(match.group("localizer")))


def parse_run_dir(run_dir: Path) -> tuple[str, str] | None:
    parsed = parse_run_name(run_dir.name)
    if parsed is not None:
        return parsed
    if run_dir.parent.name and run_dir.parent.name != "runs":
        return (run_dir.parent.name, normalize_localizer(run_dir.name))
    return None


def load_json_dict(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def localization_summary_path(run_dir: Path) -> Path | None:
    raw_path = run_dir / "eval.summary.localization.json"
    if raw_path.is_file():
        return raw_path
    complete_path = run_dir / "eval.summary.localization.complete.json"
    if complete_path.is_file():
        return complete_path
    return None


def payload_for_localizer(payload: dict[str, Any], localizer_arm: str) -> dict[str, Any]:
    arms = payload.get("arms") if isinstance(payload.get("arms"), dict) else {}
    paired = payload.get("paired") if isinstance(payload.get("paired"), dict) else {}
    out = dict(payload)
    out["arms"] = {
        "baseline": arms.get("baseline", {}),
        "localized": arms.get(localizer_arm, {}),
        "gold_localized": arms.get("gold_localized", {}),
    }
    out["paired"] = {}
    if f"baseline_vs_{localizer_arm}" in paired:
        out["paired"]["baseline_vs_localized"] = paired[f"baseline_vs_{localizer_arm}"]
    if "baseline_vs_gold_localized" in paired:
        out["paired"]["baseline_vs_gold_localized"] = paired["baseline_vs_gold_localized"]
    if f"{localizer_arm}_vs_gold_localized" in paired:
        out["paired"]["localized_vs_gold_localized"] = paired[f"{localizer_arm}_vs_gold_localized"]
    return out


def load_summary(path: Path) -> RunSummary | None:
    parsed = parse_run_dir(path.parent)
    payload = load_json_dict(path)
    if parsed is None or not payload:
        return None
    backbone, localizer = parsed
    localization_path = localization_summary_path(path.parent)
    return RunSummary(
        name=f"{backbone}_vs_{localizer}_sandboxed",
        path=path,
        run_dir=path.parent,
        backbone=backbone,
        localizer=localizer,
        payload=payload,
        localization_path=localization_path,
        localization_payload=load_json_dict(localization_path),
    )


def load_summaries(path: Path) -> list[RunSummary]:
    payload = load_json_dict(path)
    if not payload:
        return []

    if path.parent.parent.name == "runs":
        backbone = path.parent.name
        arms = payload.get("arms")
        if not isinstance(arms, dict):
            return []
        runs: list[RunSummary] = []
        for localizer_arm in sorted(name for name in arms if name.endswith("_loc")):
            localizer = normalize_localizer(localizer_arm)
            loc_dir = path.parent / localizer_arm
            localization_path = localization_summary_path(loc_dir)
            runs.append(
                RunSummary(
                    name=f"{backbone}_vs_{localizer}_sandboxed",
                    path=path,
                    run_dir=loc_dir,
                    backbone=backbone,
                    localizer=localizer,
                    payload=payload_for_localizer(payload, localizer_arm),
                    localization_path=localization_path,
                    localization_payload=load_json_dict(localization_path),
                )
            )
        return runs

    loaded = load_summary(path)
    return [loaded] if loaded is not None else []


def arm_run_dir(run: RunSummary, arm_name: str) -> Path:
    if arm_name == "baseline":
        return run.run_dir.parent / "baseline"
    if arm_name == "gold_localized":
        return run.run_dir.parent / "gold_localized"
    if arm_name == "localized":
        return run.run_dir
    return run.run_dir.parent / arm_name


def pretty(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("_", " ").replace("-", " ")).strip()


def display_backbone(backbone: str) -> str:
    return BACKBONE_LABEL.get(backbone, pretty(backbone))


def arm(summary: RunSummary, arm_name: str) -> dict[str, Any]:
    arms = summary.payload.get("arms")
    if isinstance(arms, dict) and isinstance(arms.get(arm_name), dict):
        return arms[arm_name]
    return {}


def localization_arm(summary: RunSummary) -> dict[str, Any]:
    arms = summary.localization_payload.get("arms")
    if isinstance(arms, dict) and isinstance(arms.get("localized"), dict):
        return arms["localized"]
    return {}


def fmt_decimal(value: float, *, digits: int, signed: bool = False) -> str:
    formatted = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    if signed and not formatted.startswith(("+", "-")):
        return f"+{formatted}"
    return formatted


def fmt_rate(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{fmt_decimal(100.0 * float(value), digits=1)}%"


def fmt_rate_fixed(value: Any, digits: int = 1) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def rate_from_counts(count: Any, total: Any) -> float | None:
    if not isinstance(count, int) or not isinstance(total, int) or total <= 0:
        return None
    return count / float(total)


def fmt_number(value: Any, digits: int = 2) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):.{digits}f}"


def fmt_tokens_full(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):,.2f}"


def fmt_signed_tokens_full(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:+,.2f}"


def fmt_token_pair(tokens: TokenBreakdown) -> str:
    if tokens.input_tokens is None or tokens.output_tokens is None:
        return "n/a"
    return f"{fmt_tokens_full(tokens.input_tokens)} / {fmt_tokens_full(tokens.output_tokens)}"


def fmt_delta_p(delta: float | None, p_value: float | None, *, digits: int = 2, tokens: bool = False) -> str:
    if delta is None:
        return "n/a"
    delta_text = fmt_signed_tokens_full(delta) if tokens else f"{delta:+.{digits}f}"
    p_text = f"{p_value:.4g}" if p_value is not None else "n/a"
    return f"{delta_text}, {p_text}"


def fmt_resolved_cell(arm_payload: dict[str, Any]) -> str:
    resolved_count = arm_payload.get("resolved_count")
    total_instances = arm_payload.get("total_instances")
    resolved_rate = rate_from_counts(resolved_count, total_instances)
    if resolved_rate is None:
        resolved_rate = arm_payload.get("resolved_rate")
    if isinstance(resolved_count, int) and isinstance(total_instances, int):
        return f"{resolved_count}/{total_instances} ({fmt_rate(resolved_rate)})"
    return fmt_rate(resolved_rate)


def localization_sample_size(localized_payload: dict[str, Any]) -> int | None:
    attempted = localized_payload.get("attempted_rows")
    if isinstance(attempted, int):
        return attempted
    scored = localized_payload.get("instances_scored")
    return scored if isinstance(scored, int) else None


def localization_status_count(localized_payload: dict[str, Any], status: str) -> int | None:
    counts = localized_payload.get("localization_status_counts")
    if not isinstance(counts, dict):
        return None
    count = 0
    found = False
    for key, value in counts.items():
        if str(key).lower() == status.lower() and isinstance(value, (int, float)):
            count += int(value)
            found = True
    return count if found else 0


def localization_status_rate(localized_payload: dict[str, Any], status: str) -> float | None:
    count = localization_status_count(localized_payload, status)
    attempted = localization_sample_size(localized_payload)
    if count is None or not isinstance(attempted, int) or attempted <= 0:
        return None
    return count / float(attempted)


def fmt_localization_n(row: dict[str, Any]) -> str:
    ok_count = row.get("ok_count")
    total_count = row.get("n")
    if isinstance(ok_count, int) and isinstance(total_count, int):
        return f"{ok_count}/{total_count}"
    if isinstance(total_count, int):
        return str(total_count)
    return "n/a"


def choose_reference_summary(variants: dict[str, RunSummary]) -> RunSummary:
    for localizer in LOCALIZER_ORDER:
        if localizer in variants:
            return variants[localizer]
    return sorted(variants.values(), key=lambda run: run.name)[0]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def load_label_ids(labels_path: Path) -> list[str]:
    ids: list[str] = []
    for row in load_jsonl(labels_path):
        iid = row.get("instance_id")
        if isinstance(iid, str) and iid.strip():
            ids.append(iid.strip())
    return ids


def load_resolved_map(path: Path) -> dict[str, bool]:
    mapping: dict[str, bool] = {}
    for row in load_jsonl(path):
        iid = row.get("instance_id")
        resolved = row.get("resolved")
        if isinstance(iid, str) and iid.strip() and isinstance(resolved, bool):
            mapping[iid.strip()] = resolved
    return mapping


def token_breakdown(row: dict[str, Any], key: str) -> TokenBreakdown:
    usage = row.get(key)
    if not isinstance(usage, dict):
        return TokenBreakdown()
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")
    input_value = float(input_tokens) if isinstance(input_tokens, (int, float)) else None
    output_value = float(output_tokens) if isinstance(output_tokens, (int, float)) else None
    total_value = float(total_tokens) if isinstance(total_tokens, (int, float)) else None
    if total_value is None and input_value is not None and output_value is not None:
        total_value = input_value + output_value
    return TokenBreakdown(input_value, output_value, total_value)


def load_metric_map(path: Path) -> dict[str, InstanceMetrics]:
    mapping: dict[str, InstanceMetrics] = {}
    for row in load_jsonl(path):
        iid = row.get("instance_id")
        if not isinstance(iid, str) or not iid.strip():
            continue
        elapsed = row.get("elapsed_sec")
        usage = token_breakdown(row, "usage")
        mapping[iid.strip()] = InstanceMetrics(
            elapsed_sec=float(elapsed) if isinstance(elapsed, (int, float)) else None,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
    return mapping


def mean_token_breakdown(rows: list[dict[str, Any]], key: str) -> TokenBreakdown:
    input_values: list[float] = []
    output_values: list[float] = []
    total_values: list[float] = []
    for row in rows:
        usage = token_breakdown(row, key)
        if usage.input_tokens is not None:
            input_values.append(usage.input_tokens)
        if usage.output_tokens is not None:
            output_values.append(usage.output_tokens)
        if usage.total_tokens is not None:
            total_values.append(usage.total_tokens)

    def mean(values: list[float]) -> float | None:
        return sum(values) / float(len(values)) if values else None

    return TokenBreakdown(mean(input_values), mean(output_values), mean(total_values))


def arm_jsonl_path(run: RunSummary, arm_name: str) -> Path:
    filename = {
        "baseline": "baseline.jsonl",
        "gold_localized": "gold_localized.jsonl",
        "localized": "localized.jsonl",
    }.get(arm_name, f"{arm_name}.jsonl")
    return arm_run_dir(run, arm_name) / filename


def arm_harness_path(run: RunSummary, arm_name: str) -> Path:
    filename = {
        "baseline": "baseline.harness.eval.jsonl",
        "gold_localized": "gold_localized.harness.eval.jsonl",
        "localized": "localized.harness.eval.jsonl",
    }.get(arm_name, f"{arm_name}.harness.eval.jsonl")
    return arm_run_dir(run, arm_name) / filename


def token_metric_present(usage: dict[str, Any], key: str) -> bool:
    value = usage.get(key)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def arm_requires_stage_usage(arm_name: str) -> bool:
    return arm_name == "localized" or arm_name.endswith("_loc")


def arm_requires_cost_from_rows(rows: list[dict[str, Any]], arm_name: str) -> bool:
    for row in rows:
        usage = row.get("usage")
        if isinstance(usage, dict) and token_metric_present(usage, "cost_usd"):
            return True
        if arm_requires_stage_usage(arm_name):
            for key in ("localization_usage", "repair_usage"):
                stage_usage = row.get(key)
                if isinstance(stage_usage, dict) and token_metric_present(stage_usage, "cost_usd"):
                    return True
    return False


def complete_row_for_arm(row: dict[str, Any], arm_name: str, *, require_cost: bool) -> bool:
    if str(row.get("status", "")).lower() == "timeout":
        return False
    if str(row.get("localization_status", "")).lower() == "timeout":
        return False
    if not isinstance(row.get("resolved"), bool) or not isinstance(row.get("elapsed_sec"), (int, float)):
        return False

    usage = row.get("usage")
    if not isinstance(usage, dict):
        return False
    if not token_metric_present(usage, "total_tokens") or not token_metric_present(usage, "agent_steps"):
        return False
    if require_cost and not token_metric_present(usage, "cost_usd"):
        return False

    if arm_requires_stage_usage(arm_name):
        for key in ("localization_usage", "repair_usage"):
            stage_usage = row.get(key)
            if not isinstance(stage_usage, dict):
                return False
            if not token_metric_present(stage_usage, "total_tokens"):
                return False
            if not token_metric_present(stage_usage, "agent_steps"):
                return False
            if require_cost and not token_metric_present(stage_usage, "cost_usd"):
                return False
    return True


def load_arm_token_summary(path: Path, harness_path: Path, arm_name: str, instance_ids: list[str]) -> ArmTokenSummary:
    instance_id_set = set(instance_ids)
    resolved = load_resolved_map(harness_path)
    rows: list[dict[str, Any]] = []
    for row in load_jsonl(path):
        iid = row.get("instance_id")
        if not isinstance(iid, str) or iid not in instance_id_set:
            continue
        row_out = dict(row)
        if iid in resolved:
            row_out["resolved"] = resolved[iid]
        rows.append(row_out)

    require_cost = arm_requires_cost_from_rows(rows, arm_name)
    complete_rows = [row for row in rows if complete_row_for_arm(row, arm_name, require_cost=require_cost)]
    rows = complete_rows or rows
    localization = mean_token_breakdown(rows, "localization_usage")
    repair = mean_token_breakdown(rows, "repair_usage")
    if localization.input_tokens is None and localization.output_tokens is None and localization.total_tokens is None:
        localization = TokenBreakdown(0.0, 0.0, 0.0)
    return ArmTokenSummary(localization=localization, repair=repair)


def exact_binomial_two_sided(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    k = max(0, min(k, n))
    tail = 0.0
    p_i = math.ldexp(1.0, -n)
    for i in range(0, k + 1):
        tail += p_i
        if i < k:
            p_i = p_i * (n - i) / float(i + 1)
    return min(1.0, 2.0 * tail)


def paired_delta_ci_from_counts(b_left_only: int, c_right_only: int, n: int) -> tuple[float, float, float]:
    if n <= 0:
        return (0.0, 0.0, 0.0)
    delta = (c_right_only - b_left_only) / float(n)
    q = (b_left_only + c_right_only) / float(n)
    se = math.sqrt(max(q - delta * delta, 0.0) / float(n))
    return (delta, delta - Z_95 * se, delta + Z_95 * se)


def pair_stats_from_maps(
    *,
    backbone: str,
    comparison_key: str,
    comparison_label: str,
    left_map: dict[str, bool],
    right_map: dict[str, bool],
    instance_ids: list[str],
) -> PairStats:
    left_resolved = 0
    right_resolved = 0
    b_left_only = 0
    c_right_only = 0
    for iid in instance_ids:
        left = bool(left_map.get(iid, False))
        right = bool(right_map.get(iid, False))
        left_resolved += int(left)
        right_resolved += int(right)
        if left and not right:
            b_left_only += 1
        elif right and not left:
            c_right_only += 1

    n = len(instance_ids)
    delta, ci_low, ci_high = paired_delta_ci_from_counts(b_left_only, c_right_only, n)
    p_raw = exact_binomial_two_sided(min(b_left_only, c_right_only), b_left_only + c_right_only)
    return PairStats(
        backbone=backbone,
        backbone_label=display_backbone(backbone),
        comparison_key=comparison_key,
        comparison_label=comparison_label,
        n=n,
        left_resolved=left_resolved,
        right_resolved=right_resolved,
        b_left_only=b_left_only,
        c_right_only=c_right_only,
        delta_rate=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_raw=p_raw,
    )


def mean(values: list[float]) -> float | None:
    return sum(values) / float(len(values)) if values else None


def wins_losses_ties(values: list[float], *, lower_is_better: bool) -> tuple[int, int, int, float | None]:
    wins = 0
    losses = 0
    ties = 0
    for value in values:
        if abs(value) < 1e-12:
            ties += 1
        elif (value < 0) == lower_is_better:
            wins += 1
        else:
            losses += 1
    discordant = wins + losses
    if discordant == 0:
        return (wins, losses, ties, None)
    return (wins, losses, ties, exact_binomial_two_sided(min(wins, losses), discordant))


def build_efficiency_stats(
    *,
    backbone: str,
    comparison_key: str,
    left_metrics: dict[str, InstanceMetrics],
    right_metrics: dict[str, InstanceMetrics],
    instance_ids: list[str],
) -> EfficiencyStats:
    time_deltas: list[float] = []
    input_token_deltas: list[float] = []
    output_token_deltas: list[float] = []
    for iid in instance_ids:
        if iid not in left_metrics or iid not in right_metrics:
            continue
        left = left_metrics[iid]
        right = right_metrics[iid]
        if isinstance(left.elapsed_sec, float) and isinstance(right.elapsed_sec, float):
            time_deltas.append(right.elapsed_sec - left.elapsed_sec)
        if isinstance(left.input_tokens, float) and isinstance(right.input_tokens, float):
            input_token_deltas.append(right.input_tokens - left.input_tokens)
        if isinstance(left.output_tokens, float) and isinstance(right.output_tokens, float):
            output_token_deltas.append(right.output_tokens - left.output_tokens)

    _, _, _, p_time = wins_losses_ties(time_deltas, lower_is_better=True)
    _, _, _, p_input_tokens = wins_losses_ties(input_token_deltas, lower_is_better=True)
    _, _, _, p_output_tokens = wins_losses_ties(output_token_deltas, lower_is_better=True)
    return EfficiencyStats(
        backbone=backbone,
        comparison_key=comparison_key,
        delta_time_mean=mean(time_deltas),
        p_time=p_time,
        delta_input_tokens_mean=mean(input_token_deltas),
        p_input_tokens=p_input_tokens,
        delta_output_tokens_mean=mean(output_token_deltas),
        p_output_tokens=p_output_tokens,
    )


def build_stats(
    runs: list[RunSummary],
    label_ids: list[str],
) -> tuple[dict[str, dict[str, RunSummary]], list[PairStats], list[EfficiencyStats], list[dict[str, Any]]]:
    grouped: dict[str, dict[str, RunSummary]] = {}
    for run in runs:
        grouped.setdefault(run.backbone, {})[run.localizer] = run

    primary_rows: list[PairStats] = []
    efficiency_rows: list[EfficiencyStats] = []
    localization_rows: list[dict[str, Any]] = []

    for backbone in sorted(grouped):
        variants = grouped[backbone]
        reference = choose_reference_summary(variants)
        baseline_resolved = load_resolved_map(arm_harness_path(reference, "baseline"))
        gold_resolved = load_resolved_map(arm_harness_path(reference, "gold_localized"))
        localized_resolved = {
            localizer: load_resolved_map(arm_harness_path(run, "localized"))
            for localizer, run in variants.items()
        }

        for comparison_key, left_label, right_label, localizer in PRIMARY_COMPARISONS:
            if localizer == "gold":
                right_map = gold_resolved
            else:
                right_map = localized_resolved.get(localizer, {})
            if right_map:
                primary_rows.append(
                    pair_stats_from_maps(
                        backbone=backbone,
                        comparison_key=comparison_key,
                        comparison_label=f"{left_label} -> {right_label}",
                        left_map=baseline_resolved,
                        right_map=right_map,
                        instance_ids=label_ids,
                    )
                )

        baseline_metrics = load_metric_map(arm_jsonl_path(reference, "baseline"))
        gold_metrics = load_metric_map(arm_jsonl_path(reference, "gold_localized"))
        localized_metrics = {
            localizer: load_metric_map(arm_jsonl_path(run, "localized"))
            for localizer, run in variants.items()
        }
        for comparison_key, _, _, localizer in PRIMARY_COMPARISONS:
            if localizer == "gold":
                right_metrics = gold_metrics
            else:
                right_metrics = localized_metrics.get(localizer, {})
            if right_metrics:
                efficiency_rows.append(
                    build_efficiency_stats(
                        backbone=backbone,
                        comparison_key=comparison_key,
                        left_metrics=baseline_metrics,
                        right_metrics=right_metrics,
                        instance_ids=label_ids,
                    )
                )

        for localizer in LOCALIZER_ORDER:
            run = variants.get(localizer)
            if run is None:
                continue
            localized_payload = localization_arm(run)
            localization_rows.append(
                {
                    "backbone": backbone,
                    "backbone_label": display_backbone(backbone),
                    "localizer": localizer,
                    "localizer_label": LOCALIZER_LABEL.get(localizer, pretty(localizer)),
                    "n": localization_sample_size(localized_payload),
                    "ok_count": localization_status_count(localized_payload, "ok"),
                    "f1": localized_payload.get("f1"),
                    "exact_match": localized_payload.get("exact_match"),
                    "hit_at_1": localized_payload.get("hit_at_1"),
                    "mrr": localized_payload.get("mrr"),
                    "localization_timeout_rate": localization_status_rate(localized_payload, "timeout"),
                    "avg_elapsed_sec": localized_payload.get("avg_elapsed_sec"),
                    "avg_input_tokens": localized_payload.get("avg_input_tokens"),
                    "avg_output_tokens": localized_payload.get("avg_output_tokens"),
                }
            )

    return grouped, primary_rows, efficiency_rows, localization_rows


def build_markdown(runs: list[RunSummary], labels_path: Path) -> str:
    label_ids = load_label_ids(labels_path)
    if not label_ids:
        raise SystemExit(f"No label IDs found in: {labels_path}")

    grouped, primary_rows, efficiency_rows, localization_rows = build_stats(runs, label_ids)
    backbones = sorted(grouped)
    pair_lookup = {(row.backbone, row.comparison_key): row for row in primary_rows}
    efficiency_lookup = {(row.backbone, row.comparison_key): row for row in efficiency_rows}

    lines: list[str] = ["# Paper Tables", ""]

    lines.extend(
        [
            "## Standalone Localization Quality and Cost",
            "",
            "| Localizer | Artifact | Completed | Limit | Timeout | F1 | Exact | Hit@1 | MRR | Time (s) | Tokens (in/out) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for localizer in LOCALIZER_ORDER:
        rows_for_localizer = sorted(
            [row for row in localization_rows if row["localizer"] == localizer],
            key=lambda row: backbones.index(str(row["backbone"])) if row["backbone"] in backbones else len(backbones),
        )
        for idx, row in enumerate(rows_for_localizer, start=1):
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(row["localizer_label"]),
                        chr(ord("A") + idx - 1),
                        fmt_localization_n(row),
                        LOCALIZATION_TIMEOUT_LIMIT.get(localizer, "n/a"),
                        fmt_rate_fixed(row.get("localization_timeout_rate")),
                        fmt_rate_fixed(row.get("f1")),
                        fmt_rate_fixed(row.get("exact_match")),
                        fmt_rate_fixed(row.get("hit_at_1")),
                        fmt_rate_fixed(row.get("mrr")),
                        fmt_number(row.get("avg_elapsed_sec")),
                        f"{fmt_tokens_full(row.get('avg_input_tokens'))} / {fmt_tokens_full(row.get('avg_output_tokens'))}",
                    ]
                )
                + " |"
            )
    lines.append("")

    lines.extend(
        [
            "## Main Repair Results by Backbone and Intervention Arm",
            "",
            "| Backbone | Metric | Baseline | Pred-Qwen4B | Pred-Gemma4E4B | Gold |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for backbone in backbones:
        variants = grouped[backbone]
        reference = choose_reference_summary(variants)
        baseline_payload = arm(reference, "baseline")
        gold_payload = arm(reference, "gold_localized")
        qwen_payload = arm(variants["qwen4b"], "localized") if "qwen4b" in variants else {}
        gemma_payload = arm(variants["gemma4e4b"], "localized") if "gemma4e4b" in variants else {}
        empty_tokens = ArmTokenSummary(TokenBreakdown(), TokenBreakdown())
        baseline_tokens = load_arm_token_summary(
            arm_jsonl_path(reference, "baseline"),
            arm_harness_path(reference, "baseline"),
            "baseline",
            label_ids,
        )
        gold_tokens = load_arm_token_summary(
            arm_jsonl_path(reference, "gold_localized"),
            arm_harness_path(reference, "gold_localized"),
            "gold_localized",
            label_ids,
        )
        qwen_tokens = (
            load_arm_token_summary(
                arm_jsonl_path(variants["qwen4b"], "localized"),
                arm_harness_path(variants["qwen4b"], "localized"),
                "localized",
                label_ids,
            )
            if "qwen4b" in variants
            else empty_tokens
        )
        gemma_tokens = (
            load_arm_token_summary(
                arm_jsonl_path(variants["gemma4e4b"], "localized"),
                arm_harness_path(variants["gemma4e4b"], "localized"),
                "localized",
                label_ids,
            )
            if "gemma4e4b" in variants
            else empty_tokens
        )
        for row in (
            (
                display_backbone(backbone),
                "Resolved",
                fmt_resolved_cell(baseline_payload),
                fmt_resolved_cell(qwen_payload) if qwen_payload else "n/a",
                fmt_resolved_cell(gemma_payload) if gemma_payload else "n/a",
                fmt_resolved_cell(gold_payload),
            ),
            (
                "",
                "Runtime (s)",
                fmt_number(baseline_payload.get("avg_elapsed_sec")),
                fmt_number(qwen_payload.get("avg_elapsed_sec")) if qwen_payload else "n/a",
                fmt_number(gemma_payload.get("avg_elapsed_sec")) if gemma_payload else "n/a",
                fmt_number(gold_payload.get("avg_elapsed_sec")),
            ),
            (
                "",
                "Localization tokens (in/out)",
                fmt_token_pair(baseline_tokens.localization),
                fmt_token_pair(qwen_tokens.localization),
                fmt_token_pair(gemma_tokens.localization),
                fmt_token_pair(gold_tokens.localization),
            ),
            (
                "",
                "Repair tokens (in/out)",
                fmt_token_pair(baseline_tokens.repair),
                fmt_token_pair(qwen_tokens.repair),
                fmt_token_pair(gemma_tokens.repair),
                fmt_token_pair(gold_tokens.repair),
            ),
        ):
            lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines.extend(
        [
            "## Paired Comparisons Against Baseline",
            "",
            "| Backbone | Comparison | Delta Resolved, p | 95% CI | Delta Time, p | Delta Input Tokens, p | Delta Output Tokens, p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    comparison_order = [key for key, *_ in PRIMARY_COMPARISONS]
    for backbone in backbones:
        for comparison_key in comparison_order:
            pair = pair_lookup.get((backbone, comparison_key))
            efficiency = efficiency_lookup.get((backbone, comparison_key))
            if pair is None or efficiency is None:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        pair.backbone_label,
                        PAPER_COMPARISON_LABEL.get(comparison_key, pair.comparison_label),
                        f"{100.0 * pair.delta_rate:+.1f} ({pair.p_raw:.4g})",
                        f"[{100.0 * pair.ci_low:+.1f}, {100.0 * pair.ci_high:+.1f}]",
                        fmt_delta_p(efficiency.delta_time_mean, efficiency.p_time),
                        fmt_delta_p(efficiency.delta_input_tokens_mean, efficiency.p_input_tokens, tokens=True),
                        fmt_delta_p(efficiency.delta_output_tokens_mean, efficiency.p_output_tokens, tokens=True),
                    ]
                )
                + " |"
            )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate PAPER_TABLES.md.")
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("artifacts/runs"),
        help="Directory containing run folders with eval.summary.complete.json",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("artifacts/protocol/labels/verified_test.jsonl"),
        help="Label file listing benchmark instance IDs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/paper/out/PAPER_TABLES.md"),
        help="Output markdown path.",
    )
    parser.add_argument("--summary", action="append", type=Path, default=[], help="Explicit summary path.")
    parser.add_argument(
        "--paper-tables-only",
        action="store_true",
        help="Accepted for compatibility; this script only writes paper tables.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary_paths = args.summary if args.summary else discover_summary_paths(args.runs_root)
    if not summary_paths:
        raise SystemExit("No summary files found.")

    runs = [run for path in summary_paths for run in load_summaries(path)]
    if not runs:
        raise SystemExit("No parseable summary files found for paper comparison.")

    markdown_text = build_markdown(runs, args.labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown_text, encoding="utf-8")

    print(f"Wrote {args.out} using {len(runs)} summaries.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
