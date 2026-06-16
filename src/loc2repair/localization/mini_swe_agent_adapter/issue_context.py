from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


def default_agent_prompt(issue_title: str, issue_body: str, issue_comments: str) -> str:
    return (
        f"Issue title:\n{issue_title or '(empty)'}\n---------------\n"
        f"Issue body:\n{issue_body or '(empty)'}\n---------------\n"
        f"Issue comments:\n{issue_comments or '(none)'}\n---------------\n"
        "Locate all repository files that likely need to be changed to fix this issue.\n\n"
    )


def extract_focus_terms(text: str, max_terms: int = 20) -> List[str]:
    if not text:
        return []

    candidates: List[str] = []
    candidates.extend(re.findall(r"`([^`]+)`", text))
    candidates.extend(
        re.findall(r"\b[A-Za-z0-9_./-]+\.(?:py|js|ts|java|go|rs|cpp|c|rb|toml|json|yaml|yml)\b", text)
    )
    candidates.extend(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", text))

    out: List[str] = []
    seen = set()
    for item in candidates:
        value = item.strip()
        if not value:
            continue
        lower = value.lower()
        if len(lower) < 3 or lower in seen:
            continue
        seen.add(lower)
        out.append(value)
        if len(out) >= max_terms:
            break
    return out


def issue_prompt_blocks(row: Dict[str, Any], issue_mode: str) -> Tuple[str, str, str]:
    title = str(row.get("issue_title") or "")
    issue_text = str(row.get("issue_text") or "")
    body = str(row.get("issue_body") or "") or issue_text
    comments = str(row.get("issue_comments") or "")

    if issue_mode == "title_body":
        return title, body, ""

    if issue_mode == "title_body_comments":
        return title, body, comments

    if issue_mode == "enhanced_title_body_comments":
        merged = "\n".join([title, body, comments]).strip()
        terms = extract_focus_terms(merged)
        enhanced_body = body
        if terms:
            enhanced_body = (f"{body}\n\n" "Focus terms:\n" + "\n".join(f"- {term}" for term in terms)).strip()
        return title, enhanced_body, comments

    raise ValueError(f"Unsupported issue_mode: {issue_mode}")
