from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .github import (
    fetch_commit,
    fetch_issue,
    fetch_issue_comments,
    fetch_pull_request,
    get_github_headers,
    gh_get_bytes,
    pr_exists,
)
from .patches import clean_patch_text, guess_pr_number_from_instance_id, safe_list, split_patch_by_file
from .snapshot import extract_zipball, flatten_snapshot_root


def extract_linked_issue_numbers_from_pr_body(body: str) -> List[int]:
    if not body:
        return []
    pattern = re.compile(r"\b(?:fix|fixes|close|closes|resolve|resolves)\s+#(\d+)\b", re.IGNORECASE)
    nums = [int(m.group(1)) for m in pattern.finditer(body)]
    seen = set()
    out = []
    for n in nums:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def clean_commit_json(raw_commit: Dict[str, Any], project_id: str) -> Dict[str, Any]:
    def iso_no_z(s: Optional[str]) -> Optional[str]:
        if not s:
            return None
        return s[:-1] if s.endswith("Z") else s

    commit_meta = raw_commit.get("commit") or {}
    author_meta = commit_meta.get("author") or {}
    committer_meta = commit_meta.get("committer") or {}
    stats = raw_commit.get("stats") or {}
    files = raw_commit.get("files") or []

    author = raw_commit.get("author") or {}
    committer = raw_commit.get("committer") or {}

    return {
        "commit_sha": raw_commit.get("sha"),
        "project_id": project_id,
        "author_id": str(author.get("id")) if author.get("id") is not None else None,
        "committer_id": str(committer.get("id")) if committer.get("id") is not None else None,
        "message": commit_meta.get("message"),
        "authored_at": iso_no_z(author_meta.get("date")),
        "committed_at": iso_no_z(committer_meta.get("date")),
        "additions": stats.get("additions"),
        "deletions": stats.get("deletions"),
        "files_changed": len(files) if isinstance(files, list) else None,
    }


def clean_issue_json(
    raw_issue: Dict[str, Any],
    project_id: str,
    raw_comments: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    def iso_no_z(s: Optional[str]) -> Optional[str]:
        if not s:
            return None
        return s[:-1] if s.endswith("Z") else s

    state = raw_issue.get("state")
    user = raw_issue.get("user") or {}
    assignee = raw_issue.get("assignee") or {}

    labels = raw_issue.get("labels") or []
    label_names = []
    for lb in labels:
        if isinstance(lb, dict) and lb.get("name"):
            label_names.append(str(lb["name"]).lower())
        elif isinstance(lb, str):
            label_names.append(lb.lower())

    is_bug = any(ln == "bug" or "type: bug" in ln or "kind: bug" in ln for ln in label_names)
    is_feature = any("feature" in ln or "enhancement" in ln for ln in label_names)

    issue_obj = {
        "issue_id": str(raw_issue.get("id")) if raw_issue.get("id") is not None else None,
        "github_issue_number": raw_issue.get("number"),
        "project_id": project_id,
        "title": raw_issue.get("title"),
        "body": raw_issue.get("body") or "",
        "state": state,
        "created_at": iso_no_z(raw_issue.get("created_at")),
        "closed_at": iso_no_z(raw_issue.get("closed_at")),
        "author_id": str(user.get("id")) if user.get("id") is not None else None,
        "assignee_id": str(assignee.get("id")) if isinstance(assignee, dict) and assignee.get("id") is not None else None,
        "is_bug": bool(is_bug),
        "is_feature": bool(is_feature),
        "comments_count": raw_issue.get("comments", 0),
        "priority_label": None,
        "complexity_label": None,
    }

    comments_out = []
    for c in (raw_comments or []):
        if not isinstance(c, dict):
            continue
        c_user = c.get("user") or {}
        comments_out.append(
            {
                "comment_id": str(c.get("id")) if c.get("id") is not None else None,
                "author_id": str(c_user.get("id")) if c_user.get("id") is not None else None,
                "body": c.get("body") or "",
                "created_at": iso_no_z(c.get("created_at")),
                "updated_at": iso_no_z(c.get("updated_at")),
            }
        )
    return {"issue": issue_obj, "comments": comments_out}


def clean_file_record(record: Dict[str, Any], sha_post: Optional[str]) -> Dict[str, Any]:
    cleaned_patch = clean_patch_text(record.get("patch", ""))
    return {
        "file_path": record.get("file_path"),
        "pre_path": record.get("pre_path"),
        "status": record.get("status"),
        "additions": record.get("additions"),
        "deletions": record.get("deletions"),
        "changes": record.get("changes"),
        "patch": cleaned_patch,
        "sha_post": sha_post,
    }


def infer_pr_number(row: Dict[str, Any], headers: Dict[str, str]) -> Optional[int]:
    instance_id = str(row.get("instance_id") or "")
    repo_full = row["repo"]
    owner, repo = repo_full.split("/", 1)

    pr_num = guess_pr_number_from_instance_id(instance_id)
    if pr_num is not None and pr_exists(owner, repo, pr_num, headers):
        return pr_num
    return None


def parse_pr(row: Dict[str, Any], out_root: Path, token: str) -> Tuple[Path, Dict[str, Any]]:
    headers = get_github_headers(token)

    def iso_no_z(text: Optional[str]) -> Optional[str]:
        if not text:
            return None
        return text[:-1] if text.endswith("Z") else text

    repo_full = row["repo"]
    instance_id = str(row.get("instance_id") or "")
    fail_to_pass = safe_list(row.get("FAIL_TO_PASS"))
    pass_to_pass = safe_list(row.get("PASS_TO_PASS"))
    base_commit = row["base_commit"]
    patch = row.get("patch") or ""
    problem_statement = row.get("problem_statement")

    owner, repo = repo_full.split("/", 1)

    pr_num = infer_pr_number(row, headers)
    if pr_num is not None:
        pr_folder_name = f"pr_{pr_num}"
    else:
        inst = str(row.get("instance_id") or "unknown_instance")
        pr_folder_name = f"pr_unknown_{inst}"

    folder_repo = out_root / f"{owner}__{repo}"
    folder_pr = folder_repo / pr_folder_name
    snapshot_dir = folder_pr / "snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    swebench_instance_payload = {
        "instance_id": instance_id,
        "repo": repo_full,
        "base_commit": base_commit,
        "problem_statement": problem_statement or "",
        "hints_text": str(row.get("hints_text") or ""),
        "version": str(row.get("version") or ""),
        "environment_setup_commit": str(row.get("environment_setup_commit") or ""),
        "fail_to_pass": fail_to_pass,
        "pass_to_pass": pass_to_pass,
    }
    (folder_pr / "swebench_instance.json").write_text(
        json.dumps(swebench_instance_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Resolve PR metadata used by manifest/issue/commit output without writing pull_request.json.
    sha_post = None
    linked_issue_ids: List[int] = []
    pr_id = None
    pr_state = None
    pr_created_at = None
    if pr_num is not None:
        pr_json_raw = fetch_pull_request(owner, repo, pr_num, headers)
        pr_id = str(pr_json_raw.get("id")) if pr_json_raw.get("id") is not None else None
        if pr_json_raw.get("merged") is True or pr_json_raw.get("merged_at"):
            pr_state = "merged"
        else:
            pr_state = pr_json_raw.get("state")
        pr_created_at = iso_no_z(pr_json_raw.get("created_at"))

        # For one-commit PRs, prefer the actual head commit sha (the change commit).
        # Fallback to merge commit sha when head sha is missing.
        sha_post = pr_json_raw.get("head", {}).get("sha") or pr_json_raw.get("merge_commit_sha")
        linked_issue_ids = extract_linked_issue_numbers_from_pr_body(pr_json_raw.get("body") or "")

    # Write commit.json (post-change commit when available).
    commit_sha = sha_post or base_commit
    commit_raw = fetch_commit(owner, repo, commit_sha, headers)
    commit_clean = clean_commit_json(commit_raw, project_id=repo_full)
    (folder_pr / "commit.json").write_text(json.dumps(commit_clean, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write issue.json from linked issue when available; otherwise fallback to SWE-bench statement.
    issue_written = False
    issue_id = None
    if pr_num is not None and linked_issue_ids:
        issue_num = linked_issue_ids[0]
        raw_issue = fetch_issue(owner, repo, issue_num, headers)
        if raw_issue is not None:
            raw_comments = fetch_issue_comments(owner, repo, issue_num, headers)
            issue_clean = clean_issue_json(raw_issue, project_id=repo_full, raw_comments=raw_comments)
            (folder_pr / "issue.json").write_text(json.dumps(issue_clean, ensure_ascii=False, indent=2), encoding="utf-8")
            issue_id = issue_clean.get("issue", {}).get("issue_id")
            issue_written = True

    if not issue_written:
        fallback_issue = {
            "issue": {
                "issue_id": None,
                "github_issue_number": linked_issue_ids[0] if linked_issue_ids else None,
                "project_id": repo_full,
                "title": None,
                "body": problem_statement or "",
                "state": None,
                "created_at": None,
                "closed_at": None,
                "author_id": None,
                "assignee_id": None,
                "is_bug": False,
                "is_feature": False,
                "comments_count": 0,
                "priority_label": None,
                "complexity_label": None,
            },
            "comments": [],
        }
        (folder_pr / "issue.json").write_text(json.dumps(fallback_issue, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write snapshot/ from pre-change repository state.
    zip_url = f"https://api.github.com/repos/{owner}/{repo}/zipball/{base_commit}"
    zip_bytes = gh_get_bytes(zip_url, headers)
    extract_zipball(zip_bytes, snapshot_dir)
    flatten_snapshot_root(snapshot_dir)

    # Write files.jsonl with gold patch file paths.
    file_chunks = split_patch_by_file(patch)
    files_jsonl_path = folder_pr / "files.jsonl"
    with files_jsonl_path.open("w", encoding="utf-8") as f_out:
        for fc in file_chunks:
            cleaned_record = clean_file_record(fc, sha_post=sha_post)
            f_out.write(json.dumps(cleaned_record, ensure_ascii=False) + "\n")

    manifest_row = {
        "instance_id": instance_id,
        "project_id": repo_full,
        "owner": owner,
        "name": repo,
        "pr_id": pr_id,
        "pr_number": pr_num,
        "issue_id": issue_id,
        "commit_sha": commit_clean.get("commit_sha"),
        "parent_sha": base_commit,
        "state": pr_state,
        "created_at": pr_created_at,
        "file_count": len(file_chunks),
        "fail_to_pass_count": len(fail_to_pass),
        "pass_to_pass_count": len(pass_to_pass),
        "swebench_instance_path": str((folder_pr / "swebench_instance.json").relative_to(out_root)),
        "errors": [],
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    return folder_pr, manifest_row
