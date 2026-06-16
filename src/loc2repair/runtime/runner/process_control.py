from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import SandboxRunSpec
from .sandbox import build_docker_exec_argv

_ACTIVE_PROCESS_GROUPS: set[int] = set()
_ACTIVE_PROCESS_GROUPS_LOCK = threading.Lock()
_ACTIVE_DOCKER_CONTAINERS: set[str] = set()
_ACTIVE_DOCKER_CONTAINERS_LOCK = threading.Lock()


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _signal_process_groups_and_pids(pids: List[int], sig: signal.Signals) -> None:
    pgids: set[int] = set()
    for pid in pids:
        try:
            pgids.add(os.getpgid(pid))
        except OSError:
            continue

    for pgid in pgids:
        try:
            os.killpg(pgid, sig)
        except OSError:
            continue

    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            continue


def _workspace_mini_pids(workspace: Path) -> List[int]:
    proc_root = Path("/proc")
    if not proc_root.exists():
        return []

    workspace_resolved = workspace.resolve()
    self_pid = os.getpid()
    pids: List[int] = []

    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == self_pid:
            continue

        try:
            cmdline_raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not cmdline_raw:
            continue

        argv0 = cmdline_raw.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()
        if not argv0 or Path(argv0).name != "mini":
            continue

        try:
            proc_cwd = Path(os.readlink(entry / "cwd")).resolve()
        except OSError:
            continue

        if proc_cwd == workspace_resolved or proc_cwd.is_relative_to(workspace_resolved):
            pids.append(pid)

    return pids


def _register_process_group(pgid: int) -> None:
    with _ACTIVE_PROCESS_GROUPS_LOCK:
        _ACTIVE_PROCESS_GROUPS.add(pgid)


def _unregister_process_group(pgid: int) -> None:
    with _ACTIVE_PROCESS_GROUPS_LOCK:
        _ACTIVE_PROCESS_GROUPS.discard(pgid)


def _register_docker_container(name: str) -> None:
    with _ACTIVE_DOCKER_CONTAINERS_LOCK:
        _ACTIVE_DOCKER_CONTAINERS.add(name)


def _unregister_docker_container(name: str) -> None:
    with _ACTIVE_DOCKER_CONTAINERS_LOCK:
        _ACTIVE_DOCKER_CONTAINERS.discard(name)


def _force_remove_docker_container(name: str) -> None:
    try:
        subprocess.run(
            ["docker", "rm", "-f", name],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except BaseException:  # noqa: BLE001
        pass


def _kill_all_active_docker_containers() -> None:
    with _ACTIVE_DOCKER_CONTAINERS_LOCK:
        names = list(_ACTIVE_DOCKER_CONTAINERS)
    for name in names:
        _force_remove_docker_container(name)
    with _ACTIVE_DOCKER_CONTAINERS_LOCK:
        _ACTIVE_DOCKER_CONTAINERS.clear()


def kill_all_active_process_groups() -> None:
    with _ACTIVE_PROCESS_GROUPS_LOCK:
        pgids = list(_ACTIVE_PROCESS_GROUPS)
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            continue
    time.sleep(0.4)
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            continue
    _kill_lingering_mini_processes()
    _kill_all_active_docker_containers()


def _kill_lingering_mini_processes(workspace: Optional[Path] = None) -> None:
    if workspace is not None:
        # Timeout cleanup must be task-scoped to avoid killing sibling workers.
        target_pids = _workspace_mini_pids(workspace)
        if not target_pids:
            return
        _signal_process_groups_and_pids(target_pids, signal.SIGTERM)
        try:
            time.sleep(0.4)
        except BaseException:  # noqa: BLE001
            pass
        still_alive = [pid for pid in target_pids if _pid_exists(pid)]
        if still_alive:
            _signal_process_groups_and_pids(still_alive, signal.SIGKILL)
        return

    # Fallback for agent subprocesses that escaped process groups.
    # IMPORTANT: do not use a broad `pkill -f "mini --exit-immediately"` pattern:
    # it can match this runner's own argv because cmd templates include that text.
    by_name_cmd = ["pkill", "-x"]  # exact process name match only (mini)
    by_path_patterns = [
        r"^/home/vscode/.local/bin/mini --exit-immediately",
        r"^/usr/local/bin/mini --exit-immediately",
        r"^mini --exit-immediately",
    ]
    for sig in ("TERM", "KILL"):
        # 1) Kill exact process-name mini.
        try:
            subprocess.run(
                [*by_name_cmd, f"-{sig}", "mini"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
        except BaseException:  # noqa: BLE001
            pass

        # 2) Fallback for full-path mini invocations, anchored to argv start.
        for pattern in by_path_patterns:
            try:
                subprocess.run(
                    ["pkill", f"-{sig}", "-f", pattern],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                )
            except BaseException:  # noqa: BLE001
                continue
        if sig == "TERM":
            try:
                time.sleep(0.4)
            except BaseException:  # noqa: BLE001
                pass


def run_subprocess(
    *,
    cmd: str,
    cwd: Path,
    env: Dict[str, str],
    timeout_s: int,
    inject_submit_on_timeout: bool = True,
    sandbox: Optional[SandboxRunSpec] = None,
) -> tuple[int, float, str, str, Optional[str]]:
    def _inject_auto_submit(proc: subprocess.Popen[Any]) -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except OSError:
                try:
                    proc.send_signal(signal.SIGINT)
                except OSError:
                    pass

        stream = proc.stdin
        if stream is None:
            return
        try:
            # Match localization adapter timeout behavior: ask mini to switch to
            # user mode and submit final output so traces/usage can flush.
            stream.write("/u\n")
            stream.write("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")
            stream.flush()
        except OSError:
            return
        except Exception:  # noqa: BLE001
            return

    def _terminate_process_tree(proc: subprocess.Popen[Any], grace_seconds: float = 3.0) -> None:
        if proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None

        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGINT)
                proc.wait(timeout=max(1.0, grace_seconds))
                return
            except (subprocess.TimeoutExpired, ProcessLookupError):
                pass
            except OSError:
                pass
            try:
                os.killpg(pgid, signal.SIGTERM)
                proc.wait(timeout=grace_seconds)
                return
            except (subprocess.TimeoutExpired, ProcessLookupError):
                pass
            except OSError:
                pass
            try:
                os.killpg(pgid, signal.SIGKILL)
                proc.wait(timeout=1.0)
                return
            except Exception:  # noqa: BLE001
                pass

        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=max(1.0, grace_seconds))
            return
        except (subprocess.TimeoutExpired, OSError):
            pass
        try:
            proc.terminate()
            proc.wait(timeout=grace_seconds)
            return
        except (subprocess.TimeoutExpired, OSError):
            pass
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except BaseException:  # noqa: BLE001
            pass

    started = time.perf_counter()
    error: Optional[str] = None
    proc: Optional[subprocess.Popen[Any]] = None
    container_name: Optional[str] = None
    exec_cmd: Any = cmd
    use_shell = True
    proc_cwd = str(cwd)
    proc_stdin: Any = subprocess.PIPE
    exit_code = 1

    if sandbox is not None and sandbox.config.enabled:
        exec_cmd, container_name = build_docker_exec_argv(cmd, env, sandbox)
        use_shell = False
        proc_cwd = None
        proc_stdin = subprocess.PIPE

    try:
        if container_name is not None:
            _register_docker_container(container_name)
        proc = subprocess.Popen(
            exec_cmd,
            shell=use_shell,
            cwd=proc_cwd,
            env=None if not use_shell else env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=proc_stdin,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        _register_process_group(proc.pid)
        try:
            exit_code = int(proc.wait(timeout=timeout_s))
        except subprocess.TimeoutExpired:
            if inject_submit_on_timeout and proc.stdin is not None:
                _inject_auto_submit(proc)
            _terminate_process_tree(proc)
            if use_shell:
                _kill_lingering_mini_processes(workspace=cwd)
            if container_name is not None:
                _force_remove_docker_container(container_name)
            exit_code = 124
            error = f"timeout:{timeout_s}s"
    except FileNotFoundError as exc:
        exit_code = 127
        error = f"subprocess_not_found:{exc}"
    finally:
        if proc is not None:
            _unregister_process_group(proc.pid)
        if container_name is not None:
            _unregister_docker_container(container_name)
    elapsed = time.perf_counter() - started
    return exit_code, elapsed, "", "", error
