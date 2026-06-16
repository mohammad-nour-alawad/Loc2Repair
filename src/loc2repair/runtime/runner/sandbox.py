from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

from loc2repair.utils.text import safe_text

from .config import SandboxConfig, SandboxMounts, SandboxRunSpec

REPO_ROOT = Path(__file__).resolve().parents[4]
SANDBOX_ENV_PREFIX_ALLOWLIST = (
    "OPENAI_",
    "REPAIR_",
    "LOCALIZATION_",
    "LLM_",
    "MSWEA_",
    "LOC_REPAIR_",
    "SWEBENCH_",
)
SANDBOX_ENV_EXACT_ALLOWLIST = {
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONUNBUFFERED",
}


def build_sandbox_mounts(
    *,
    config: SandboxConfig,
    workspace: Path,
    out_dir: Path,
    task_file: Path,
) -> SandboxMounts:
    return SandboxMounts(
        workspace_host=workspace.resolve(),
        out_dir_host=out_dir.resolve(),
        task_file_host=task_file.resolve(),
        repo_root_host=REPO_ROOT.resolve(),
        workspace_container=config.container_workspace,
        out_dir_container=config.container_out,
        task_file_container=config.container_task_file,
    )


def map_host_path_to_container(path: Path, mounts: SandboxMounts) -> str:
    resolved = path.resolve()
    if resolved == mounts.workspace_host or resolved.is_relative_to(mounts.workspace_host):
        rel = resolved.relative_to(mounts.workspace_host)
        return str(Path(mounts.workspace_container) / rel)
    if resolved == mounts.out_dir_host or resolved.is_relative_to(mounts.out_dir_host):
        rel = resolved.relative_to(mounts.out_dir_host)
        return str(Path(mounts.out_dir_container) / rel)
    if resolved == mounts.task_file_host:
        return mounts.task_file_container
    return str(path)


def _safe_container_name(value: str) -> str:
    text = safe_text(value).lower()
    if not text:
        return "task"
    normalized = re.sub(r"[^a-z0-9_.-]+", "-", text)
    normalized = normalized.strip("-._")
    if not normalized:
        return "task"
    return normalized[:40]


def _parse_csv_set(raw: str) -> set[str]:
    out: set[str] = set()
    for chunk in raw.split(","):
        key = safe_text(chunk)
        if key:
            out.add(key)
    return out


def _sandbox_extra_env_names() -> set[str]:
    return _parse_csv_set(safe_text(os.environ.get("LOC_REPAIR_SANDBOX_EXTRA_ENV")))


def _filter_sandbox_env(env: Dict[str, str]) -> Dict[str, str]:
    extra_allow = _sandbox_extra_env_names()
    filtered: Dict[str, str] = {}
    for key, value in env.items():
        if key in SANDBOX_ENV_EXACT_ALLOWLIST or key in extra_allow:
            filtered[key] = value
            continue
        if any(key.startswith(prefix) for prefix in SANDBOX_ENV_PREFIX_ALLOWLIST):
            filtered[key] = value
    return filtered


def _needs_repo_root_mount(cmd: str, env: Dict[str, str], repo_root: Path) -> bool:
    repo_text = str(repo_root)
    if repo_text and repo_text in cmd:
        return True
    for value in env.values():
        if repo_text and repo_text in safe_text(value):
            return True
    return False


def _path_for_docker_daemon(path: Path, host_path_map: List[Tuple[str, str]]) -> str:
    resolved = str(path.resolve())
    for local_prefix, host_prefix in host_path_map:
        if resolved == local_prefix:
            return host_prefix
        if resolved.startswith(local_prefix + "/"):
            return host_prefix + resolved[len(local_prefix) :]
    return resolved


def build_docker_exec_argv(cmd: str, env: Dict[str, str], sandbox: SandboxRunSpec) -> tuple[List[str], str]:
    short_iid = _safe_container_name(sandbox.instance_id)
    container_name = f"locrepair-{sandbox.stage}-{short_iid}-{uuid.uuid4().hex[:8]}"

    mounts = sandbox.mounts
    config = sandbox.config
    container_env = _filter_sandbox_env(env)
    # Never forward host HOME/XDG paths into the sandbox. Keep mini state under
    # the mounted workspace so trajectories survive container teardown.
    sandbox_home = str(Path(mounts.workspace_container) / ".sandbox_home")
    container_env["HOME"] = sandbox_home
    container_env["XDG_CONFIG_HOME"] = str(Path(sandbox_home) / ".config")
    container_env["XDG_CACHE_HOME"] = str(Path(sandbox_home) / ".cache")
    try:
        (mounts.workspace_host / ".sandbox_home").mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    workspace_src = _path_for_docker_daemon(mounts.workspace_host, config.host_path_map)
    out_src = _path_for_docker_daemon(mounts.out_dir_host, config.host_path_map)
    task_file_src = _path_for_docker_daemon(mounts.task_file_host, config.host_path_map)
    repo_root_src = _path_for_docker_daemon(mounts.repo_root_host, config.host_path_map)
    argv = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--init",
        "--interactive",
        "--network",
        config.network,
        "--ipc",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--mount",
        f"type=bind,src={workspace_src},dst={mounts.workspace_container}",
        "--mount",
        f"type=bind,src={out_src},dst={mounts.out_dir_container}",
        "--mount",
        f"type=bind,src={task_file_src},dst={mounts.task_file_container},readonly",
        "--workdir",
        mounts.workspace_container,
    ]
    if _needs_repo_root_mount(cmd, container_env, mounts.repo_root_host):
        argv.extend(
            [
                "--mount",
                f"type=bind,src={repo_root_src},dst={mounts.repo_root_host},readonly",
            ]
        )
    if config.user:
        argv.extend(["--user", config.user])
    if config.read_only_root:
        argv.append("--read-only")
        argv.extend(["--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=1024m"])
        argv.extend(["--tmpfs", "/run:rw,noexec,nosuid,nodev,size=16m"])
    if config.pids_limit is not None:
        argv.extend(["--pids-limit", str(config.pids_limit)])
    if config.memory:
        argv.extend(["--memory", config.memory])
    if config.cpus is not None:
        argv.extend(["--cpus", str(config.cpus)])

    for key, value in container_env.items():
        if not key:
            continue
        argv.extend(["--env", f"{key}={value}"])

    argv.extend([config.image, "bash", "-lc", cmd])
    return argv, container_name
