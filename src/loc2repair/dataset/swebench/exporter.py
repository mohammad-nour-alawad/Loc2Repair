from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

from .github import check_github_auth
from .records import parse_pr


def load_swebench_verified(split: str = "test"):
    ds = load_dataset("SWE-bench/SWE-bench_Verified", split=split)
    print(f"[SWE-bench] Loaded: {ds} (split={split})")
    return ds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export SWE-bench Verified instances into issue-commit-dataset style folders "
            "with snapshot/files/issue metadata and test specs."
        )
    )
    parser.add_argument("--split", default="test", help="SWE-bench Verified split to export.")
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/exported_swebench_verified"))
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of rows to export.")
    parser.add_argument("--start-index", type=int, default=0, help="Start offset in dataset split.")
    parser.add_argument(
        "--append-manifest",
        action="store_true",
        help="Append to existing manifest instead of truncating it.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()

    token = os.getenv("github_token")
    if not token:
        raise RuntimeError("No github_token in .env (expected github_token=...).")

    check_github_auth(token)
    ds = load_swebench_verified(split=args.split)
    n = len(ds)
    start = max(0, int(args.start_index))
    stop = n
    if args.limit is not None and args.limit > 0:
        stop = min(n, start + int(args.limit))

    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_root / "manifest.jsonl"
    if not args.append_manifest:
        with manifest_path.open("w", encoding="utf-8"):
            pass

    exported = 0
    failed = 0

    for i in range(start, stop):
        ex = ds[i]
        print(f"\n=== Processing {i + 1}/{n} | instance_id={ex.get('instance_id')} ===")
        try:
            folder, manifest_row = parse_pr(ex, args.out_root, token)
            with manifest_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
            exported += 1
            print(f"[OK] Exported to: {folder}")
        except Exception as exc:
            failed += 1
            print(f"[ERROR] Failed on index {i}: {exc}")

    summary = {
        "split": args.split,
        "out_root": str(args.out_root),
        "start_index": start,
        "stop_index": stop,
        "requested": max(0, stop - start),
        "exported": exported,
        "failed": failed,
        "manifest_path": str(manifest_path),
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return 0 if failed == 0 else 1
