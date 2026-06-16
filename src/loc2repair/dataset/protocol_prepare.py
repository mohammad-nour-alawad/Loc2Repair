#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from loc2repair.utils.io import iter_jsonl, read_json, write_json, write_jsonl
from loc2repair.utils.text import safe_string_list, safe_text


def _manifest_identity(row: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[int], Optional[str]]:
    owner = row.get("owner") or row.get("repo_owner") or row.get("project_owner")
    repo = row.get("name") or row.get("repo") or row.get("repo_name") or row.get("project_name")
    pr_number = row.get("pr_number") or row.get("github_pr_number")
    if isinstance(pr_number, str) and pr_number.isdigit():
        pr_number = int(pr_number)
    instance_id = safe_text(row.get("instance_id"))
    return owner if isinstance(owner, str) else None, repo if isinstance(repo, str) else None, pr_number if isinstance(pr_number, int) else None, instance_id or None


def _iter_manifest(dataset_root: Path) -> Iterator[Dict[str, Any]]:
    manifest_path = dataset_root / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.jsonl not found at {manifest_path}")
    yield from iter_jsonl(manifest_path)


def _load_issue_payload(issue_path: Path) -> Dict[str, Any]:
    payload = read_json(issue_path)
    if not isinstance(payload, dict):
        return {"issue": {}, "comments": []}
    return payload


def _build_instance(dataset_root: Path, row: Dict[str, Any], split: str) -> Tuple[Optional[Dict[str, Any]], str]:
    owner, repo, pr_number, instance_id = _manifest_identity(row)
    if not owner or not repo or pr_number is None:
        return None, "invalid_manifest_identity"

    repo_dir = dataset_root / f"{owner}__{repo}"
    pr_dir = repo_dir / f"pr_{pr_number}"
    issue_path = pr_dir / "issue.json"
    files_path = pr_dir / "files.jsonl"
    commit_path = pr_dir / "commit.json"
    snapshot_dir = pr_dir / "snapshot"
    swebench_instance_path = pr_dir / "swebench_instance.json"

    if not issue_path.exists() or not files_path.exists() or not commit_path.exists() or not snapshot_dir.exists():
        return None, "missing_required_pr_files"
    if not swebench_instance_path.exists():
        return None, "missing_swebench_instance_json"

    swebench_instance = read_json(swebench_instance_path)
    if not isinstance(swebench_instance, dict):
        return None, "invalid_swebench_instance_json"

    issue_payload = _load_issue_payload(issue_path)
    issue_data = issue_payload.get("issue") if isinstance(issue_payload, dict) else {}
    issue_title = safe_text(issue_data.get("title")) if isinstance(issue_data, dict) else ""
    issue_body = safe_text(issue_data.get("body")) if isinstance(issue_data, dict) else ""

    commit_payload = read_json(commit_path)
    commit_sha = ""
    if isinstance(commit_payload, dict):
        commit_sha = safe_text(commit_payload.get("commit_sha"))
    commit_sha = commit_sha or safe_text(row.get("commit_sha"))
    if not commit_sha:
        return None, "missing_commit_sha"

    gold_files: List[str] = []
    for file_row in iter_jsonl(files_path):
        path = safe_text(file_row.get("file_path"))
        if path:
            gold_files.append(path)
    gold_files = sorted(set(gold_files))
    if not gold_files:
        return None, "empty_gold_files"

    instance_id = instance_id or safe_text(swebench_instance.get("instance_id"))
    if not instance_id:
        return None, "missing_instance_id"

    repo_name = f"{owner}/{repo}"

    task_row = {
        "instance_id": instance_id,
        "split": split,
        "repo": repo_name,
        "owner": owner,
        "name": repo,
        "pr_number": pr_number,
        "commit_sha": commit_sha,
        "issue_title": issue_title,
        "issue_body": issue_body,
        "issue_text": safe_text(swebench_instance.get("problem_statement")) or issue_body,
        "issue_comments": "",
        "hints_text": safe_text(swebench_instance.get("hints_text")),
        "snapshot_path": str(snapshot_dir.relative_to(dataset_root)),
        "swebench_instance_path": str(swebench_instance_path.relative_to(dataset_root)),
        "fail_to_pass": safe_string_list(swebench_instance.get("fail_to_pass")),
        "pass_to_pass": safe_string_list(swebench_instance.get("pass_to_pass")),
        "version": safe_text(swebench_instance.get("version")),
    }

    label_row = {
        "instance_id": instance_id,
        "split": split,
        "repo": repo_name,
        "pr_number": pr_number,
        "commit_sha": commit_sha,
        "gold_files": gold_files,
    }
    return {"task": task_row, "label": label_row}, "ok"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare loc-repair benchmark task/label files from exported SWE-bench Verified data")
    parser.add_argument("--dataset-root", type=Path, default=Path("artifacts/exported_swebench_verified"))
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/protocol"))
    parser.add_argument("--split-name", default="verified_test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()

    tasks: List[Dict[str, Any]] = []
    labels: List[Dict[str, Any]] = []
    scanned = 0
    skipped: Dict[str, int] = {}

    for row in _iter_manifest(args.dataset_root):
        scanned += 1
        built, reason = _build_instance(args.dataset_root, row, args.split_name)
        if built is None:
            skipped[reason] = skipped.get(reason, 0) + 1
        else:
            tasks.append(built["task"])
            labels.append(built["label"])
            if args.limit is not None and args.limit > 0 and len(tasks) >= args.limit:
                break

        if args.log_every > 0 and scanned % args.log_every == 0:
            elapsed = max(0.001, time.perf_counter() - started)
            print(
                f"[prepare] scanned={scanned} built={len(tasks)} skipped={sum(skipped.values())} "
                f"elapsed={elapsed:.1f}s rate={scanned/elapsed:.1f}rows/s"
            )

    if not tasks:
        raise RuntimeError("No valid tasks built from dataset root")

    args.out_root.mkdir(parents=True, exist_ok=True)
    tasks_path = args.out_root / "tasks" / f"{args.split_name}.jsonl"
    labels_path = args.out_root / "labels" / f"{args.split_name}.jsonl"
    write_jsonl(tasks_path, tasks)
    write_jsonl(labels_path, labels)

    stats = {
        "dataset_root": str(args.dataset_root),
        "out_root": str(args.out_root),
        "split_name": args.split_name,
        "scanned_manifest_rows": scanned,
        "instances": len(tasks),
        "repos": len({row.get("repo") for row in tasks}),
        "skipped_rows_by_reason": dict(sorted(skipped.items())),
        "tasks_path": str(tasks_path),
        "labels_path": str(labels_path),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.out_root / "stats.json", stats)
    print("[prepare] done")
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
