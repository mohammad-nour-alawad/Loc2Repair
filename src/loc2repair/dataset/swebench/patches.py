from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

DIFF_HEADER_RE = re.compile(r"^diff --git a/(.*?) b/(.*?)\s*$", re.MULTILINE)
ALT_FILE_HEADER_RE = re.compile(r"^--- a/(.*?)\n\+\+\+ b/(.*?)\s*$", re.MULTILINE)


def safe_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(v) for v in value if isinstance(v, str)]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(v) for v in parsed if isinstance(v, str)]
        except json.JSONDecodeError:
            pass
        return [line.strip() for line in text.splitlines() if line.strip()]
    return []


def guess_pr_number_from_instance_id(instance_id: str) -> Optional[int]:
    if not instance_id:
        return None
    m = re.search(r"-(\d+)$", str(instance_id))
    if not m:
        return None
    return int(m.group(1))


def split_patch_by_file(patch: str) -> List[Dict[str, Any]]:
    if not patch:
        return []

    def build_chunks(matches: List[re.Match[str]], start_from_header: bool) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        for i, m in enumerate(matches):
            a_path, b_path = m.group(1), m.group(2)
            start = m.start() if start_from_header else m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(patch)
            text = patch[start:end].rstrip() + "\n"
            if not text.strip():
                continue

            status = "modified"
            if "new file mode" in text or a_path == "dev/null":
                status = "added"
            elif "deleted file mode" in text or b_path == "dev/null":
                status = "removed"
            elif "rename from" in text and "rename to" in text:
                status = "renamed"

            file_path = b_path if b_path != "dev/null" else a_path
            pre_path = a_path if a_path != "dev/null" else file_path

            additions = 0
            deletions = 0
            for line in text.splitlines():
                if line.startswith("+++ ") or line.startswith("--- ") or line.startswith("diff --git") or line.startswith("@@"):
                    continue
                if line.startswith("+"):
                    additions += 1
                elif line.startswith("-"):
                    deletions += 1
            changes = additions + deletions

            chunks.append(
                {
                    "file_path": file_path,
                    "pre_path": pre_path,
                    "status": status,
                    "patch": text,
                    "additions": additions,
                    "deletions": deletions,
                    "changes": changes,
                }
            )
        return chunks

    # Primary format: full git unified diff sections with diff --git headers
    matches = list(DIFF_HEADER_RE.finditer(patch))
    chunks = build_chunks(matches, start_from_header=True) if matches else []

    # Fallback format: patches with only ---/+++ file headers
    if not chunks:
        alt_matches = list(ALT_FILE_HEADER_RE.finditer(patch))
        chunks = build_chunks(alt_matches, start_from_header=False) if alt_matches else []

    if not chunks:
        return []

    # Merge repeated sections for the same file (can happen in some aggregate patches).
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for c in chunks:
        key = c["file_path"]
        if key not in merged:
            merged[key] = dict(c)
            order.append(key)
            continue
        merged[key]["patch"] = (merged[key]["patch"].rstrip() + "\n" + c["patch"].lstrip()).rstrip() + "\n"
        merged[key]["additions"] += c.get("additions", 0) or 0
        merged[key]["deletions"] += c.get("deletions", 0) or 0
        merged[key]["changes"] += c.get("changes", 0) or 0
        if merged[key].get("status") != c.get("status"):
            merged[key]["status"] = "modified"

    return [merged[k] for k in order]


def clean_patch_text(per_file_patch: str) -> str:
    if not per_file_patch:
        return ""

    lines = per_file_patch.splitlines()
    out = []
    keep = False
    for line in lines:
        if line.startswith("@@"):
            keep = True
        if keep:
            if line.strip() == r"\ No newline at end of file":
                continue
            out.append(line)
    return "\n".join(out).rstrip()
