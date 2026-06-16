#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ARM_ORDER = ("baseline", "localized", "gold_localized")
ARM_LABEL = {
    "baseline": "Baseline",
    "localized": "Localized",
    "gold_localized": "Gold Localized",
}
ARM_COLOR = {
    "baseline": "#4C78A8",
    "localized": "#2E8B57",
    "gold_localized": "#D4AF37",
}
LOCALIZED_VARIANT_ORDER = ("localized_qwen4b", "localized_gemma4e4b")
LOCALIZED_VARIANT_LABELS = {
    "localized_qwen4b": "Localized (Qwen4B)",
    "localized_gemma4e4b": "Localized (Gemma4E4B)",
}
LOCALIZED_VARIANT_PANEL_LABELS = {
    "localized_qwen4b": "(a) Pred-Qwen4B",
    "localized_gemma4e4b": "(b) Pred-Gemma4E4B",
}
LOCALIZED_VARIANT_CONDITION_LABELS = {
    "localized_qwen4b": "Pred-Qwen4B",
    "localized_gemma4e4b": "Pred-Gemma4E4B",
}
VARIANT_COLOR = {
    "baseline": "#4C78A8",
    "localized_qwen4b": "#2E8B57",
    "localized_gemma4e4b": "#C44E52",
    "gold_localized": "#D4AF37",
    "localized_other": "#9467BD",
}
BACKBONE_ORDER = ("gemma4_26b_a4b_it", "glm47", "qwen35a3b")
BACKBONE_LABELS = {
    "gemma4_26b_a4b_it": "Gemma4",
    "glm47": "GLM-4.7",
    "qwen35a3b": "Qwen3.5",
}
BACKBONE_MARKERS = {
    "gemma4_26b_a4b_it": "o",
    "glm47": "s",
    "qwen35a3b": "^",
}
RUN_NAME_PATTERN = re.compile(r"^(?P<backbone>.+?)_vs_(?P<localizer>.+?)_sandboxed$")


@dataclass
class ArmMetrics:
    resolved_rate: float | None = None
    resolved_count: int | None = None
    total_instances: int | None = None
    avg_elapsed_sec: float | None = None
    avg_total_tokens: float | None = None


@dataclass
class RunMetrics:
    name: str
    display_name: str
    backbone: str | None = None
    localizer: str | None = None
    arms: dict[str, ArmMetrics] = field(default_factory=lambda: {arm: ArmMetrics() for arm in ARM_ORDER})
    delta_localized_vs_baseline_pp: float | None = None
    delta_gold_vs_baseline_pp: float | None = None


@dataclass(frozen=True)
class TrendPoint:
    backbone: str
    backbone_label: str
    variant: str
    variant_label: str
    resolved_rate_pct: float
    avg_elapsed_sec: float
    avg_tokens_k: float


def discover_summary_paths(runs_root: Path) -> list[Path]:
    return sorted(path for path in runs_root.rglob("eval.summary.complete.json") if path.is_file())


def parse_run_name(name: str) -> tuple[str | None, str | None]:
    match = RUN_NAME_PATTERN.match(name.strip())
    if not match:
        return (None, None)
    return (match.group("backbone"), match.group("localizer"))


def parse_run_dir(run_dir: Path) -> tuple[str | None, str | None]:
    backbone, localizer = parse_run_name(run_dir.name)
    if backbone is not None:
        return (backbone, localizer)
    if run_dir.parent.name and run_dir.parent.name != "runs":
        return (run_dir.parent.name, run_dir.name)
    return (None, None)


def prettify_token(text: str) -> str:
    cleaned = text.strip().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_localizer(localizer: str | None) -> str | None:
    if localizer is None:
        return None
    cleaned = localizer.strip().lower()
    if cleaned.endswith("_loc"):
        cleaned = cleaned[: -len("_loc")]
    return cleaned or None


def localizer_display_label(localizer: str | None) -> str:
    key = normalize_localizer(localizer)
    if key is None:
        return "localized"
    if key in {"qwen4b", "gemma4e4b"}:
        return key
    return prettify_token(key)


def display_name_from_path(summary_path: Path) -> str:
    backbone, localizer = parse_run_dir(summary_path.parent)
    if backbone is not None:
        return f"{prettify_token(backbone)} ({localizer_display_label(localizer)})"
    return prettify_token(summary_path.parent.name.replace("_sandboxed", ""))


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


def summary_variants(summary_path: Path, payload: dict[str, Any]) -> list[tuple[str, str | None, str | None, str, dict[str, Any]]]:
    if summary_path.parent.parent.name == "runs":
        backbone = summary_path.parent.name
        arms = payload.get("arms")
        if isinstance(arms, dict):
            variants: list[tuple[str, str | None, str | None, str, dict[str, Any]]] = []
            for localizer_arm in sorted(name for name in arms if name.endswith("_loc")):
                localizer = normalize_localizer(localizer_arm)
                variants.append(
                    (
                        f"{backbone}_vs_{localizer}_sandboxed",
                        backbone,
                        localizer,
                        f"{prettify_token(backbone)} ({localizer_display_label(localizer)})",
                        payload_for_localizer(payload, localizer_arm),
                    )
                )
            return variants

    run_name = summary_path.parent.name
    backbone, localizer = parse_run_dir(summary_path.parent)
    return [(run_name, backbone, localizer, display_name_from_path(summary_path), payload)]


def as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def as_int(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def populate_arm_level_deltas(run: RunMetrics) -> None:
    base = run.arms["baseline"].resolved_rate
    loc = run.arms["localized"].resolved_rate
    gold = run.arms["gold_localized"].resolved_rate
    if base is not None and loc is not None:
        run.delta_localized_vs_baseline_pp = 100.0 * (loc - base)
    if base is not None and gold is not None:
        run.delta_gold_vs_baseline_pp = 100.0 * (gold - base)


def load_runs_from_summaries(summary_paths: list[Path]) -> list[RunMetrics]:
    runs: list[RunMetrics] = []
    for summary_path in sorted(summary_paths):
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        for run_name, backbone, localizer, display_name, variant_payload in summary_variants(summary_path, payload):
            run = RunMetrics(name=run_name, display_name=display_name, backbone=backbone, localizer=localizer)
            arms = variant_payload.get("arms")
            if isinstance(arms, dict):
                for arm in ARM_ORDER:
                    arm_payload = arms.get(arm)
                    if not isinstance(arm_payload, dict):
                        continue
                    run.arms[arm] = ArmMetrics(
                        resolved_rate=as_float(arm_payload.get("resolved_rate")),
                        resolved_count=as_int(arm_payload.get("resolved_count")),
                        total_instances=as_int(arm_payload.get("total_instances")),
                        avg_elapsed_sec=as_float(arm_payload.get("avg_elapsed_sec")),
                        avg_total_tokens=as_float(arm_payload.get("avg_total_tokens")),
                    )

            populate_arm_level_deltas(run)
            paired = variant_payload.get("paired")
            if isinstance(paired, dict):
                if run.delta_localized_vs_baseline_pp is None:
                    base_vs_localized = paired.get("baseline_vs_localized")
                    if isinstance(base_vs_localized, dict):
                        delta = as_float(base_vs_localized.get("delta_resolved_rate"))
                        if delta is not None:
                            run.delta_localized_vs_baseline_pp = 100.0 * delta
                if run.delta_gold_vs_baseline_pp is None:
                    base_vs_gold = paired.get("baseline_vs_gold_localized")
                    if isinstance(base_vs_gold, dict):
                        delta = as_float(base_vs_gold.get("delta_resolved_rate"))
                        if delta is not None:
                            run.delta_gold_vs_baseline_pp = 100.0 * delta

            runs.append(run)
    return runs


def wrap_labels(runs: list[RunMetrics], width: int = 16) -> list[str]:
    return [textwrap.fill(run.display_name, width=width) for run in runs]


def annotate_bars(ax: plt.Axes, bars: Any, values: list[float], label_fmt: str) -> None:
    for rect, value in zip(bars, values):
        if math.isnan(value):
            continue
        ax.annotate(
            label_fmt.format(value),
            xy=(rect.get_x() + rect.get_width() / 2.0, rect.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def draw_grouped_bars(
    ax: plt.Axes,
    runs: list[RunMetrics],
    value_getter: Callable[[RunMetrics, str], float | None],
    ylabel: str,
    title: str,
    value_label_fmt: str,
) -> None:
    x = list(range(len(runs)))
    width = 0.25
    for idx, arm in enumerate(ARM_ORDER):
        offset = (idx - 1) * width
        values = [value_getter(run, arm) if value_getter(run, arm) is not None else math.nan for run in runs]
        bars = ax.bar(
            [i + offset for i in x],
            values,
            width=width,
            label=ARM_LABEL[arm],
            color=ARM_COLOR[arm],
            alpha=0.9,
        )
        annotate_bars(ax, bars, values, value_label_fmt)

    ax.set_xticks(x)
    ax.set_xticklabels(wrap_labels(runs))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)


def draw_delta_bars(ax: plt.Axes, runs: list[RunMetrics]) -> None:
    x = list(range(len(runs)))
    width = 0.33
    loc_values = [
        run.delta_localized_vs_baseline_pp if run.delta_localized_vs_baseline_pp is not None else math.nan
        for run in runs
    ]
    gold_values = [
        run.delta_gold_vs_baseline_pp if run.delta_gold_vs_baseline_pp is not None else math.nan
        for run in runs
    ]

    bars_loc = ax.bar(
        [i - width / 2 for i in x],
        loc_values,
        width=width,
        label="Localized - Baseline",
        color=ARM_COLOR["localized"],
        alpha=0.9,
    )
    bars_gold = ax.bar(
        [i + width / 2 for i in x],
        gold_values,
        width=width,
        label="Gold - Baseline",
        color=ARM_COLOR["gold_localized"],
        alpha=0.9,
    )
    annotate_bars(ax, bars_loc, loc_values, "{:+.1f}")
    annotate_bars(ax, bars_gold, gold_values, "{:+.1f}")

    ax.axhline(0.0, color="black", linewidth=1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(wrap_labels(runs))
    ax.set_ylabel("Resolved Rate Delta (pp)")
    ax.set_title("Delta vs Baseline")
    ax.grid(axis="y", alpha=0.25)


def save_dashboard_plot(runs: list[RunMetrics], out_path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    draw_grouped_bars(
        axes[0, 0],
        runs,
        value_getter=lambda run, arm: (
            100.0 * run.arms[arm].resolved_rate if run.arms[arm].resolved_rate is not None else None
        ),
        ylabel="Resolved Rate (%)",
        title="Resolved Rate",
        value_label_fmt="{:.1f}%",
    )
    draw_delta_bars(axes[0, 1], runs)
    draw_grouped_bars(
        axes[1, 0],
        runs,
        value_getter=lambda run, arm: run.arms[arm].avg_elapsed_sec,
        ylabel="Avg Time (s)",
        title="Average Time",
        value_label_fmt="{:.0f}",
    )
    draw_grouped_bars(
        axes[1, 1],
        runs,
        value_getter=lambda run, arm: (
            run.arms[arm].avg_total_tokens / 1000.0 if run.arms[arm].avg_total_tokens is not None else None
        ),
        ylabel="Avg Tokens (thousands)",
        title="Average Tokens",
        value_label_fmt="{:.0f}k",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Loc2Repair Runs Comparison Dashboard", fontsize=16, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def localized_variant_key(localizer: str | None) -> str:
    key = normalize_localizer(localizer)
    if key == "qwen4b":
        return "localized_qwen4b"
    if key == "gemma4e4b":
        return "localized_gemma4e4b"
    return f"localized_{key or 'other'}"


def localized_variant_label(localizer: str | None) -> str:
    key = localized_variant_key(localizer)
    if key in LOCALIZED_VARIANT_LABELS:
        return LOCALIZED_VARIANT_LABELS[key]
    clean = key[len("localized_") :] if key.startswith("localized_") else key
    return f"Localized ({prettify_token(clean)})"


def backbone_key(run: RunMetrics) -> str:
    if run.backbone:
        return run.backbone
    return re.sub(r"_vs_.*$", "", run.name.strip()) or run.name.strip()


def backbone_label(key: str) -> str:
    return BACKBONE_LABELS.get(key, prettify_token(key))


def backbone_sort_key(key: str) -> tuple[int, str]:
    if key in BACKBONE_ORDER:
        return (BACKBONE_ORDER.index(key), key)
    return (len(BACKBONE_ORDER), backbone_label(key).lower())


def backbone_marker(key: str) -> str:
    if key in BACKBONE_MARKERS:
        return BACKBONE_MARKERS[key]
    fallback_markers = ("D", "P", "X", "v", "<", ">", "h")
    return fallback_markers[sum(ord(char) for char in key) % len(fallback_markers)]


def variant_sort_key(variant: str) -> tuple[int, str]:
    if variant == "baseline":
        return (0, variant)
    if variant in LOCALIZED_VARIANT_ORDER:
        return (1 + LOCALIZED_VARIANT_ORDER.index(variant), variant)
    if variant.startswith("localized_"):
        return (50, variant)
    if variant == "gold_localized":
        return (99, variant)
    return (100, variant)


def variant_color(variant: str) -> str:
    if variant in VARIANT_COLOR:
        return VARIANT_COLOR[variant]
    if variant.startswith("localized_"):
        return VARIANT_COLOR["localized_other"]
    return "#4C78A8"


def collect_trend_points(runs: list[RunMetrics]) -> dict[str, dict[str, list[TrendPoint]]]:
    grouped: dict[str, dict[str, list[TrendPoint]]] = {}
    for run in runs:
        localizer_variant = localized_variant_key(run.localizer)
        b_key = backbone_key(run)
        arm_points: list[TrendPoint] = []
        for arm in ARM_ORDER:
            arm_metrics = run.arms.get(arm)
            if arm_metrics is None:
                continue
            if (
                arm_metrics.resolved_rate is None
                or arm_metrics.avg_elapsed_sec is None
                or arm_metrics.avg_total_tokens is None
            ):
                continue

            if arm == "localized":
                variant = localized_variant_key(run.localizer)
                variant_label = localized_variant_label(run.localizer)
            elif arm == "baseline":
                variant = "baseline"
                variant_label = ARM_LABEL["baseline"]
            else:
                variant = "gold_localized"
                variant_label = ARM_LABEL["gold_localized"]

            arm_points.append(
                TrendPoint(
                    backbone=b_key,
                    backbone_label=backbone_label(b_key),
                    variant=variant,
                    variant_label=variant_label,
                    resolved_rate_pct=100.0 * arm_metrics.resolved_rate,
                    avg_elapsed_sec=arm_metrics.avg_elapsed_sec,
                    avg_tokens_k=arm_metrics.avg_total_tokens / 1000.0,
                )
            )

        if len(arm_points) == len(ARM_ORDER):
            grouped.setdefault(localizer_variant, {})[b_key] = sorted(
                arm_points,
                key=lambda point: variant_sort_key(point.variant),
            )
    return grouped


def save_effectiveness_efficiency_plot(runs: list[RunMetrics], out_path: Path, dpi: int) -> None:
    grouped = collect_trend_points(runs)
    localizer_order = [variant for variant in LOCALIZED_VARIANT_ORDER if variant in grouped]
    localizer_order.extend(sorted(variant for variant in grouped if variant not in localizer_order))
    if not localizer_order:
        raise SystemExit("No runs with complete resolved/time/token metrics available for plotting.")

    backbones = sorted(
        {backbone for by_backbone in grouped.values() for backbone in by_backbone},
        key=backbone_sort_key,
    )
    marker_map = {backbone: backbone_marker(backbone) for backbone in backbones}

    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
        }
    ):
        fig, axes = plt.subplots(1, len(localizer_order), figsize=(7.2, 2.75), sharey=True)
        if len(localizer_order) == 1:
            axes = [axes]

        label_offsets: dict[tuple[str, str], tuple[int, int]] = {
            ("localized_qwen4b", "glm47"): (7, 3),
            ("localized_qwen4b", "qwen35a3b"): (6, 7),
            ("localized_qwen4b", "gemma4_26b_a4b_it"): (6, 4),
            ("localized_gemma4e4b", "glm47"): (7, 4),
            ("localized_gemma4e4b", "qwen35a3b"): (6, 8),
            ("localized_gemma4e4b", "gemma4_26b_a4b_it"): (6, 4),
        }

        for ax, localizer_variant in zip(axes, localizer_order):
            for backbone in sorted(grouped[localizer_variant], key=backbone_sort_key):
                points = grouped[localizer_variant][backbone]
                xs = [point.avg_elapsed_sec for point in points]
                ys = [point.resolved_rate_pct for point in points]
                ax.plot(xs, ys, color="#6F6F6F", linewidth=0.8, alpha=0.72, zorder=1)
                for start, end in zip(points, points[1:]):
                    ax.annotate(
                        "",
                        xy=(end.avg_elapsed_sec, end.resolved_rate_pct),
                        xytext=(start.avg_elapsed_sec, start.resolved_rate_pct),
                        arrowprops={
                            "arrowstyle": "->",
                            "color": "#6F6F6F",
                            "lw": 0.9,
                            "alpha": 0.78,
                            "shrinkA": 5,
                            "shrinkB": 5,
                            "mutation_scale": 8,
                        },
                        zorder=2,
                    )
                for point in points:
                    ax.scatter(
                        point.avg_elapsed_sec,
                        point.resolved_rate_pct,
                        s=42,
                        marker=marker_map[point.backbone],
                        color=variant_color(point.variant),
                        edgecolor="#222222",
                        linewidth=0.45,
                        alpha=0.98,
                        zorder=3,
                    )

                label_point = points[-1]
                dx, dy = label_offsets.get((localizer_variant, backbone), (5, 3))
                ax.annotate(
                    backbone_label(backbone),
                    xy=(label_point.avg_elapsed_sec, label_point.resolved_rate_pct),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=8.8,
                    color="#222222",
                )

            ax.set_title(
                LOCALIZED_VARIANT_PANEL_LABELS.get(localizer_variant, localized_variant_label(localizer_variant))
            )
            ax.set_xlabel("Average Elapsed Time (s)")
            ax.set_xlim(475.0, 1100.0)
            ax.set_ylim(34.0, 66.0)
            ax.grid(color="#D8D8D8", linewidth=0.55, alpha=0.65)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:.0f}"))
            for spine in ax.spines.values():
                spine.set_color("#BFBFBF")
                spine.set_linewidth(0.7)

        axes[0].set_ylabel("Resolved rate (%)")
        condition_variants = ["baseline", *localizer_order, "gold_localized"]
        condition_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=variant_color(variant),
                markeredgecolor="#222222",
                markeredgewidth=0.45,
                markersize=4.8,
                label=(
                    LOCALIZED_VARIANT_CONDITION_LABELS.get(variant)
                    or ("Gold" if variant == "gold_localized" else ARM_LABEL.get(variant, variant))
                ),
            )
            for variant in condition_variants
        ]

        fig.tight_layout(rect=(0.02, 0.09, 1.0, 0.98), w_pad=1.0)
        fig.legend(
            handles=condition_handles,
            loc="lower center",
            ncol=len(condition_handles),
            frameon=False,
            bbox_to_anchor=(0.5, 0.035),
            columnspacing=0.95,
            handletextpad=0.35,
            borderaxespad=0.0,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the paper comparison dashboard and tradeoff plot.")
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("artifacts/runs"),
        help="Directory containing run folders with eval.summary.complete.json",
    )
    parser.add_argument("--summary", action="append", type=Path, default=[], help="Explicit summary path.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/paper/out"),
        help="Output directory for comparison_dashboard.png and effectiveness_efficiency_tradeoff.png.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="DPI for saved plots.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plt.style.use("seaborn-v0_8-whitegrid")

    summary_paths = args.summary if args.summary else discover_summary_paths(args.runs_root)
    if not summary_paths:
        raise SystemExit("No summary files found under --runs-root.")
    runs = load_runs_from_summaries(summary_paths)
    if not runs:
        raise SystemExit("No runs available for plotting.")

    dashboard_path = args.out_dir / "comparison_dashboard.png"
    tradeoff_path = args.out_dir / "effectiveness_efficiency_tradeoff.png"
    save_dashboard_plot(runs, dashboard_path, args.dpi)
    save_effectiveness_efficiency_plot(runs, tradeoff_path, args.dpi)

    print(f"Plotted {len(runs)} run(s) from {len(summary_paths)} summary file(s).")
    print(f"Wrote {dashboard_path}")
    print(f"Wrote {tradeoff_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
