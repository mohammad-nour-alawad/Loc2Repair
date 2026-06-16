from __future__ import annotations

import os
import signal
import subprocess
import sys
from typing import List

from .constants import REPO_ROOT


def run_command(cmd: List[str]) -> int:
    print("[run]", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), start_new_session=True)

    watched_signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        watched_signals.append(signal.SIGHUP)

    previous_handlers: dict[int, signal.Handlers] = {}
    interrupted = False

    def _forward_signal(signum: int, _frame: object) -> None:
        nonlocal interrupted
        if proc.poll() is not None:
            return
        interrupted = True
        try:
            os.killpg(proc.pid, signum)
        except OSError:
            try:
                proc.send_signal(signum)
            except OSError:
                pass

    try:
        for sig in watched_signals:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _forward_signal)
        while True:
            try:
                return int(proc.wait(timeout=0.5))
            except subprocess.TimeoutExpired:
                if not interrupted:
                    continue
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
                return 130
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def python_module_cmd(module: str, args: List[str]) -> List[str]:
    return [sys.executable, "-m", module, *args]
