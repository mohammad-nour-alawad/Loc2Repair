from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from pathlib import Path
from typing import Any

from loc2repair.evaluation.protocol_eval import _run_repair_root_mode


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True))
            fh.write("\n")


def _write_result(
    runs_root: Path,
    arm: str,
    instance_id: str,
    *,
    resolved: bool,
    localized: bool = False,
) -> None:
    row: dict[str, Any] = {
        "instance_id": instance_id,
        "status": "ok",
        "resolved": resolved,
        "elapsed_sec": 1.0,
        "usage": {"total_tokens": 100, "agent_steps": 2},
        "predicted_diff": "diff --git a/file.py b/file.py\n",
    }
    if localized:
        row.update(
            {
                "localization_status": "ok",
                "localization_predicted_files": ["file.py"],
                "localization_elapsed_sec": 0.25,
                "localization_usage": {"total_tokens": 10, "agent_steps": 1},
                "repair_usage": {"total_tokens": 90, "agent_steps": 1},
            }
        )

    result_path = runs_root / arm / instance_id / "result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(row, ensure_ascii=True), encoding="utf-8")


def test_repair_root_eval_ignores_non_protocol_arm_directory(tmp_path: Path) -> None:
    labels = tmp_path / "labels.jsonl"
    _write_jsonl(
        labels,
        [
            {"instance_id": "i1", "gold_files": ["file.py"]},
            {"instance_id": "i2", "gold_files": ["file.py"]},
        ],
    )

    runs_root = tmp_path / "runs"
    for instance_id in ("i1", "i2"):
        _write_result(runs_root, "baseline", instance_id, resolved=instance_id == "i1")
        _write_result(runs_root, "qwen4b_loc", instance_id, resolved=True, localized=True)
        _write_result(runs_root, "gold_localized", instance_id, resolved=True)
        _write_result(runs_root, "unused_arm", instance_id, resolved=False, localized=True)

    out = tmp_path / "summary.json"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = _run_repair_root_mode(
            Namespace(
                labels=labels,
                repair_runs_dir=runs_root,
                localized_arm=None,
                out=out,
            )
        )

    assert rc == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert set(summary["arms"]) == {"baseline", "qwen4b_loc", "gold_localized"}
    assert "baseline_vs_unused_arm" not in summary["paired"]
