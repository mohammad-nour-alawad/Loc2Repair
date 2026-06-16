from __future__ import annotations

import argparse
import contextlib
import io
import sys

import pytest

from loc2repair.cli.parser import build_parser
from loc2repair.runtime.runner.cli import parse_args as parse_runner_args


def _top_level_commands(parser: argparse.ArgumentParser) -> set[str]:
    subparsers = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)  # noqa: SLF001
    )
    return set(subparsers.choices)


def test_top_level_command_set_matches_supported_workflow() -> None:
    assert _top_level_commands(build_parser()) == {
        "build-harness-predictions",
        "eval-protocol",
        "export-verified",
        "normalize-harness-results",
        "prepare",
        "run-baseline",
        "run-gold-localized",
        "run-localized",
        "run-protocol",
        "summarize-runs",
    }


@pytest.mark.parametrize(
    "argv",
    [
        ["run-baseline"],
        ["run-localized"],
        ["run-gold-localized"],
        ["run-protocol"],
        ["eval-protocol"],
        ["summarize-runs", "--runs-dir", "runs"],
    ],
)
def test_supported_top_level_commands_still_parse(argv: list[str]) -> None:
    args = build_parser().parse_args(argv)
    assert args.cmd == argv[0]


def test_runtime_runner_rejects_unknown_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loc2repair-agent",
            "--task-file",
            "tasks.jsonl",
            "--dataset-root",
            "dataset",
            "--runs-dir",
            "runs",
            "--repair-cmd-template",
            "true",
            "--mode",
            "unsupported_mode",
        ],
    )

    with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
        parse_runner_args()
