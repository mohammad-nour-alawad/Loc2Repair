#!/usr/bin/env python3
from __future__ import annotations

from loc2repair.dataset.swebench.exporter import load_swebench_verified, main, parse_args
from loc2repair.dataset.swebench.github import (
    GITHUB_BACKOFF_BASE_S,
    GITHUB_BACKOFF_MAX_S,
    GITHUB_MAX_RETRIES,
    GITHUB_RETRY_STATUS_CODES,
    _retry_sleep_seconds,
    check_github_auth,
    fetch_commit,
    fetch_issue,
    fetch_issue_comments,
    fetch_pull_request,
    get_github_headers,
    gh_get_bytes,
    gh_get_json,
    gh_request,
    pr_exists,
)
from loc2repair.dataset.swebench.patches import (
    clean_patch_text,
    guess_pr_number_from_instance_id,
    safe_list as _safe_list,
    split_patch_by_file,
)
from loc2repair.dataset.swebench.records import (
    clean_commit_json,
    clean_file_record,
    clean_issue_json,
    extract_linked_issue_numbers_from_pr_body,
    infer_pr_number,
    parse_pr,
)
from loc2repair.dataset.swebench.snapshot import extract_zipball, flatten_snapshot_root

__all__ = [
    "GITHUB_RETRY_STATUS_CODES",
    "GITHUB_MAX_RETRIES",
    "GITHUB_BACKOFF_BASE_S",
    "GITHUB_BACKOFF_MAX_S",
    "_retry_sleep_seconds",
    "gh_request",
    "get_github_headers",
    "check_github_auth",
    "gh_get_json",
    "gh_get_bytes",
    "fetch_pull_request",
    "fetch_issue_comments",
    "fetch_commit",
    "pr_exists",
    "guess_pr_number_from_instance_id",
    "load_swebench_verified",
    "_safe_list",
    "split_patch_by_file",
    "clean_patch_text",
    "extract_zipball",
    "flatten_snapshot_root",
    "extract_linked_issue_numbers_from_pr_body",
    "clean_commit_json",
    "clean_issue_json",
    "fetch_issue",
    "clean_file_record",
    "infer_pr_number",
    "parse_pr",
    "parse_args",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
