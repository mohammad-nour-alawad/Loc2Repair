from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from loc2repair.utils.text import safe_text

DEFAULT_CONTAINER_WORKSPACE = "/sandbox/workspace"
DEFAULT_CONTAINER_OUT = "/sandbox/out"
DEFAULT_CONTAINER_TASK_FILE = "/sandbox/task/task.jsonl"


@dataclass(frozen=True)
class SandboxConfig:
    enabled: bool
    image: str
    network: str
    cpus: Optional[float]
    memory: Optional[str]
    pids_limit: Optional[int]
    user: Optional[str]
    read_only_root: bool
    container_workspace: str
    container_out: str
    container_task_file: str
    host_path_map: List[Tuple[str, str]]


@dataclass(frozen=True)
class SandboxMounts:
    workspace_host: Path
    out_dir_host: Path
    task_file_host: Path
    repo_root_host: Path
    workspace_container: str
    out_dir_container: str
    task_file_container: str


@dataclass(frozen=True)
class SandboxRunSpec:
    config: SandboxConfig
    mounts: SandboxMounts
    instance_id: str
    stage: str


def env_flag(name: str, default: bool) -> bool:
    raw = safe_text(os.environ.get(name)).lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _parse_optional_float(raw: str) -> Optional[float]:
    text = safe_text(raw)
    if not text:
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"invalid float value: {raw}") from exc


def _parse_optional_int(raw: str) -> Optional[int]:
    text = safe_text(raw)
    if not text:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"invalid integer value: {raw}") from exc


def _normalize_prefix(path_text: str) -> str:
    if path_text == "/":
        return "/"
    return path_text.rstrip("/")


def _parse_host_path_map(raw: str) -> List[Tuple[str, str]]:
    text = safe_text(raw)
    if not text:
        return []
    pairs: List[Tuple[str, str]] = []
    for chunk in text.split(","):
        rule = safe_text(chunk)
        if not rule:
            continue
        if "=" not in rule:
            raise ValueError(f"invalid host path map rule: {rule}")
        local_prefix, host_prefix = rule.split("=", 1)
        local_norm = _normalize_prefix(safe_text(local_prefix))
        host_norm = _normalize_prefix(safe_text(host_prefix))
        if not local_norm or not host_norm:
            raise ValueError(f"invalid host path map rule: {rule}")
        pairs.append((local_norm, host_norm))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def _default_sandbox_user() -> Optional[str]:
    try:
        uid = os.getuid()
        gid = os.getgid()
        return f"{uid}:{gid}"
    except AttributeError:
        return None


def build_sandbox_config(args: argparse.Namespace) -> SandboxConfig:
    mode = safe_text(args.sandbox_mode).lower()
    if mode in {"", "off", "none", "disabled"}:
        return SandboxConfig(
            enabled=False,
            image="",
            network="none",
            cpus=None,
            memory=None,
            pids_limit=None,
            user=None,
            read_only_root=False,
            container_workspace=DEFAULT_CONTAINER_WORKSPACE,
            container_out=DEFAULT_CONTAINER_OUT,
            container_task_file=DEFAULT_CONTAINER_TASK_FILE,
            host_path_map=[],
        )
    if mode != "docker":
        raise ValueError(f"unsupported --sandbox-mode: {args.sandbox_mode}")

    image = safe_text(args.sandbox_image)
    if not image:
        raise ValueError("--sandbox-mode docker requires --sandbox-image (or LOC_REPAIR_SANDBOX_IMAGE)")

    user = safe_text(args.sandbox_user) or _default_sandbox_user()
    cpus = _parse_optional_float(str(args.sandbox_cpus))
    pids_limit = _parse_optional_int(str(args.sandbox_pids_limit))
    memory = safe_text(args.sandbox_memory) or None
    host_path_map = _parse_host_path_map(safe_text(args.sandbox_host_path_map))

    return SandboxConfig(
        enabled=True,
        image=image,
        network=safe_text(args.sandbox_network) or "none",
        cpus=cpus,
        memory=memory,
        pids_limit=pids_limit,
        user=user,
        read_only_root=bool(args.sandbox_read_only_root),
        container_workspace=safe_text(args.sandbox_container_workspace) or DEFAULT_CONTAINER_WORKSPACE,
        container_out=safe_text(args.sandbox_container_out) or DEFAULT_CONTAINER_OUT,
        container_task_file=safe_text(args.sandbox_container_task_file) or DEFAULT_CONTAINER_TASK_FILE,
        host_path_map=host_path_map,
    )
