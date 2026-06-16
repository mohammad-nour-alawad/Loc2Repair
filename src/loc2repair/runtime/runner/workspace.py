from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional


def create_temp_root(*, prefix: str, workspace_root: Optional[Path]) -> Path:
    if workspace_root is None:
        return Path(tempfile.mkdtemp(prefix=prefix))
    workspace_root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(workspace_root)))


def init_workspace_git_index(workspace: Path) -> None:
    git_dir = workspace / ".git"
    if git_dir.exists():
        shutil.rmtree(git_dir, ignore_errors=True)
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=workspace, check=True)
    subprocess.run(["git", "config", "core.fileMode", "false"], cwd=workspace, check=True)
    subprocess.run(["git", "config", "user.name", "loc-repair-bench"], cwd=workspace, check=True)
    subprocess.run(["git", "config", "user.email", "loc-repair-bench@local"], cwd=workspace, check=True)
    exclude_path = workspace / ".git" / "info" / "exclude"
    excludes = [
        ".sandbox_home/",
        ".mini-swe-agent/",
        ".config/mini-swe-agent/",
        ".cache/mini-swe-agent/",
        ".loc_repair_allowed_files.txt",
    ]
    existing_excludes: set[str] = set()
    try:
        if exclude_path.exists():
            existing_excludes = {
                line.strip() for line in exclude_path.read_text(encoding="utf-8", errors="replace").splitlines()
            }
    except OSError:
        existing_excludes = set()
    try:
        with exclude_path.open("a", encoding="utf-8") as fh:
            for item in excludes:
                if item in existing_excludes:
                    continue
                fh.write(f"{item}\n")
    except OSError:
        pass
    subprocess.run(["git", "add", "-A", "."], cwd=workspace, check=True)
    subprocess.run(
        ["git", "commit", "--allow-empty", "--no-gpg-sign", "-q", "-m", "loc-repair baseline"],
        cwd=workspace,
        check=True,
    )
    baseline_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=workspace, check=True, capture_output=True)
    baseline_ref = baseline_proc.stdout.decode("utf-8", errors="replace").strip()
    if baseline_ref:
        (workspace / ".git" / "loc_repair_baseline_ref").write_text(f"{baseline_ref}\n", encoding="utf-8")


def _load_workspace_baseline_ref(workspace: Path) -> str:
    marker = workspace / ".git" / "loc_repair_baseline_ref"
    if marker.exists():
        try:
            text = marker.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            text = ""
        if re.fullmatch(r"[0-9a-f]{40}", text):
            return text
    return "HEAD"


def build_unified_diff(workspace: Path) -> tuple[str, List[str]]:
    # Use git to produce a harness-compatible patch. The previous difflib-based
    # patch generation emitted malformed hunks for many instances.
    base_ref = _load_workspace_baseline_ref(workspace)
    subprocess.run(["git", "add", "-A", "."], cwd=workspace, check=True)

    name_proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACDMRTUXB", base_ref, "--", "."],
        cwd=workspace,
        check=False,
        capture_output=True,
    )
    changed_files_text = name_proc.stdout.decode("utf-8", errors="replace")
    changed_files = [line.strip() for line in changed_files_text.splitlines() if line.strip()]

    diff_proc = subprocess.run(
        [
            "git",
            "diff",
            "--cached",
            "--binary",
            "--full-index",
            "--no-ext-diff",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            base_ref,
            "--",
            ".",
        ],
        cwd=workspace,
        check=False,
        capture_output=True,
    )
    if diff_proc.returncode not in {0, 1}:
        stderr_text = diff_proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(stderr_text or "git diff failed")

    diff_text = diff_proc.stdout.decode("utf-8", errors="replace")
    return diff_text, changed_files
