from __future__ import annotations

import re
from pathlib import Path
from typing import Any, List, Optional

from .shared import json_candidates, normalized_repo_path, runtime_log_segment, safe_predicted_files


def _extract_file_paths_from_text(text: str) -> List[str]:
    if not text.strip():
        return []

    paths: List[str] = []
    seen = set()

    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        if not re.match(r"^(\-|\*|\d+\.)\s+", raw):
            continue

        m = re.match(r"^(\-|\*|\d+\.)\s+(.+?)\s*$", raw)
        candidate = (m.group(2) if m else raw).strip().strip("`")
        if not candidate:
            continue

        candidate = candidate.strip("\"'").strip().lstrip("./")
        if " " in candidate:
            continue
        if candidate.startswith(("http://", "https://", "Title:", "Body:", "Issue")):
            continue
        if candidate.startswith(("at ", "java.", "org.", "com.", "ai.", "Caused", "Exception")):
            continue
        if "/" not in candidate and "." not in candidate:
            continue
        if "/" not in candidate and candidate.count(".") < 1:
            continue
        if candidate in seen:
            continue
        seen.add(candidate)
        paths.append(candidate)
    return paths


def extract_predicted_file_arrays_by_regex(text: str) -> List[str]:
    if not text.strip():
        return []
    out: List[str] = []
    seen = set()
    key_pattern = re.compile(r"""["'](?:predicted_files|files|targets)["']\s*:\s*\[(.*?)\]""", flags=re.IGNORECASE | re.DOTALL)
    item_pattern = re.compile(r"""["']([^"']+)["']""")
    for match in key_pattern.finditer(text):
        array_body = match.group(1) or ""
        for item in item_pattern.findall(array_body):
            path = normalized_repo_path(item)
            if not path or path in seen:
                continue
            seen.add(path)
            out.append(path)
    return out


def _strict_predicted_files(value: Any, *, allow_empty: bool = False) -> Optional[List[str]]:
    if not isinstance(value, list):
        return None
    if not value and not allow_empty:
        return None
    out: List[str] = []
    seen = set()
    for item in value:
        if not isinstance(item, str):
            return None
        path = normalized_repo_path(item)
        if not path:
            return None
        if path in seen:
            continue
        seen.add(path)
        out.append(path)
    if not out and allow_empty:
        return []
    return out or None


def _extract_strict_predicted_files_from_output_blocks(text: str) -> Optional[List[str]]:
    if not text.strip():
        return None
    blocks = re.findall(r"<output>\s*([\s\S]*?)\s*</output>", text, flags=re.IGNORECASE)
    for block in reversed(blocks):
        for candidate in reversed(json_candidates(block)):
            if "predicted_files" not in candidate:
                continue
            strict = _strict_predicted_files(candidate.get("predicted_files"), allow_empty=True)
            if strict is not None:
                return strict
        # Handle line-wrapped or otherwise malformed JSON inside <output> blocks.
        from_regex = extract_predicted_file_arrays_by_regex(block)
        strict_from_regex = _strict_predicted_files(from_regex)
        if strict_from_regex is not None:
            return strict_from_regex
    return None


def extract_strict_predicted_files(text: str) -> Optional[List[str]]:
    strict_from_output = _extract_strict_predicted_files_from_output_blocks(text)
    if strict_from_output is not None:
        return strict_from_output

    return None


def _looks_like_placeholder_path(path: str) -> bool:
    low = path.strip().lower()
    if low.startswith("path/to/file"):
        return True
    return low in {"file1", "file2", "path/to/file"}


def validate_final_predicted_files(paths: Optional[List[str]], workspace: Path) -> Optional[List[str]]:
    if paths is None:
        return None
    validated: List[str] = []
    seen = set()
    workspace_resolved = workspace.resolve()
    for path in paths:
        if _looks_like_placeholder_path(path):
            return None
        candidate = (workspace / path).resolve()
        try:
            candidate.relative_to(workspace_resolved)
        except ValueError:
            return None
        if path in seen:
            continue
        seen.add(path)
        validated.append(path)
    return validated


def _extract_predicted_files_from_step_bash(text: str) -> List[str]:
    if not text.strip():
        return []
    parsed_candidates: List[List[str]] = []
    pattern = re.compile(
        r"mini-swe-agent\s*\(step\s+\d+\s*,\s*\$[0-9]+(?:\.[0-9]+)?\s*\):([\s\S]*?)(?=mini-swe-agent\s*\(step\s+\d+\s*,\s*\$[0-9]+(?:\.[0-9]+)?\s*\):|\Z)",
        flags=re.IGNORECASE,
    )
    for step_block in pattern.finditer(text):
        block = step_block.group(1)
        cmd_match = re.search(r"```bash\s*([\s\S]*?)```", block, flags=re.IGNORECASE)
        if not cmd_match:
            continue
        cmd_text = (cmd_match.group(1) or "").strip()
        if not cmd_text:
            continue

        for candidate in json_candidates(cmd_text):
            for key in ("predicted_files", "files", "targets"):
                parsed_files = safe_predicted_files(candidate.get(key))
                if parsed_files:
                    parsed_candidates.append(parsed_files)

        from_regex = extract_predicted_file_arrays_by_regex(cmd_text)
        if from_regex:
            parsed_candidates.append(from_regex)

    if parsed_candidates:
        return parsed_candidates[-1]
    return []


def extract_predicted_files(stdout_text: str, stderr_text: str) -> List[str]:
    combined = "\n".join([stdout_text or "", stderr_text or ""]).strip()
    if not combined:
        return []

    from_step_bash = _extract_predicted_files_from_step_bash(combined)
    if from_step_bash:
        return from_step_bash

    runtime_text = runtime_log_segment(combined)
    candidates = json_candidates(runtime_text)
    for parsed in reversed(candidates):
        for key in ("predicted_files", "files", "targets"):
            from_json = safe_predicted_files(parsed.get(key))
            if from_json:
                return from_json

    from_regex = extract_predicted_file_arrays_by_regex(runtime_text)
    if from_regex:
        return from_regex

    return _extract_file_paths_from_text(runtime_text)
