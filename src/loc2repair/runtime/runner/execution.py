from __future__ import annotations

import concurrent.futures as cf
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from loc2repair.utils.io import read_jsonl
from loc2repair.utils.text import safe_string_list, safe_text


def execute_tasks(
    tasks: List[Dict[str, Any]],
    *,
    workers: int,
    runner: Callable[[Dict[str, Any]], Dict[str, Any]],
    progress_prefix: str,
    on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    if workers == 1:
        total = len(tasks)
        for idx, task in enumerate(tasks, 1):
            result = runner(task)
            results.append(result)
            if on_result is not None:
                on_result(result)
            print(f"[{progress_prefix}] {idx}/{total} {result.get('instance_id')} status={result.get('status')}")
        return results

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(runner, task) for task in tasks]
        done = 0
        total = len(futures)
        for future in cf.as_completed(futures):
            result = future.result()
            results.append(result)
            done += 1
            if on_result is not None:
                on_result(result)
            print(f"[{progress_prefix}] {done}/{total} {result.get('instance_id')} status={result.get('status')}")
    return results


def load_completed(result_rows: List[Dict[str, Any]]) -> set[str]:
    done: set[str] = set()
    for row in result_rows:
        iid = safe_text(row.get("instance_id"))
        if iid:
            done.add(iid)
    return done


def _iter_json_objects(text: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not text:
        return out
    decoder = json.JSONDecoder()
    idx = 0
    text_len = len(text)
    while idx < text_len:
        start = text.find("{", idx)
        if start < 0:
            break
        try:
            payload, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        idx = max(end, start + 1)
        if isinstance(payload, dict):
            out.append(payload)
    return out


def read_jsonl_best_effort(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    bad_lines = 0
    recovered_rows = 0
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                try:
                    payload = json.loads(text)
                    if isinstance(payload, dict):
                        rows.append(payload)
                    continue
                except json.JSONDecodeError:
                    pass

                recovered = _iter_json_objects(text)
                if recovered:
                    rows.extend(recovered)
                    recovered_rows += len(recovered)
                bad_lines += 1
    except OSError:
        return []

    if bad_lines:
        print(
            f"[resume] warning: skipped_or_recovered_invalid_jsonl_lines={bad_lines} "
            f"recovered_rows={recovered_rows} path={path}"
        )
    return rows


def load_gold_files_by_instance(labels_file: Path) -> Dict[str, List[str]]:
    mapping: Dict[str, List[str]] = {}
    for row in read_jsonl(labels_file):
        iid = safe_text(row.get("instance_id"))
        if not iid:
            continue
        gold_files = safe_string_list(row.get("gold_files"))
        if gold_files:
            mapping[iid] = gold_files
    return mapping
