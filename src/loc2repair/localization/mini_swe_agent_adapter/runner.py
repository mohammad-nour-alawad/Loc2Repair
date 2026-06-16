from __future__ import annotations

import datetime as dt
import json
import os
import queue
import signal
import shlex
import subprocess
import sys
import threading
import time
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional

from .shared import read_task_row, runtime_log_segment
from .issue_context import default_agent_prompt, issue_prompt_blocks
from .prediction_parser import extract_strict_predicted_files, validate_final_predicted_files
from .trace_store import append_trace_events, extract_step_events_from_text, load_existing_trace, write_trace_usage
from .usage import extract_usage_from_text, extract_usage_from_trajectory, merge_usage, trajectory_path_from_logs


class AdapterRunner:
    def __init__(self, args: Namespace, mini_config_path: Path) -> None:
        self.args = args
        self.mini_config_path = mini_config_path

    def _build_command_and_env(self) -> tuple[str, Dict[str, str]]:
        row = read_task_row(self.args.task_file, self.args.instance_id)
        issue_title, issue_body, issue_comments = issue_prompt_blocks(row, self.args.issue_mode)
        issue_text = str(row.get("issue_text") or "")
        agent_prompt = default_agent_prompt(issue_title=issue_title, issue_body=issue_body, issue_comments=issue_comments)

        mapping = {
            "workspace": str(self.args.workspace),
            "instance_id": self.args.instance_id,
            "issue_title": issue_title,
            "issue_body": issue_body,
            "issue_text": issue_text,
            "issue_comments": issue_comments,
            "trace_file": str(self.args.trace_file),
            "prediction_file": str(self.args.prediction_file),
            "task_file": str(self.args.task_file),
            "agent_prompt": agent_prompt,
            "mini_config_path": str(self.mini_config_path),
            "q_workspace": shlex.quote(str(self.args.workspace)),
            "q_instance_id": shlex.quote(self.args.instance_id),
            "q_issue_title": shlex.quote(issue_title),
            "q_issue_body": shlex.quote(issue_body),
            "q_issue_text": shlex.quote(issue_text),
            "q_issue_comments": shlex.quote(issue_comments),
            "q_trace_file": shlex.quote(str(self.args.trace_file)),
            "q_prediction_file": shlex.quote(str(self.args.prediction_file)),
            "q_task_file": shlex.quote(str(self.args.task_file)),
            "q_agent_prompt": shlex.quote(agent_prompt),
            "q_mini_config_path": shlex.quote(str(self.mini_config_path)),
        }
        cmd = self.args.mini_cmd_template.format(**mapping)

        env = os.environ.copy()
        env["LOCALIZATION_WORKSPACE"] = str(self.args.workspace)
        env["LOCALIZATION_TASK_FILE"] = str(self.args.task_file)
        env["LOCALIZATION_INSTANCE_ID"] = self.args.instance_id
        env["LOCALIZATION_TRACE_PATH"] = str(self.args.trace_file)
        env["LOCALIZATION_PREDICTION_PATH"] = str(self.args.prediction_file)
        env["LOCALIZATION_ISSUE_TITLE"] = issue_title
        env["LOCALIZATION_ISSUE_BODY"] = issue_body
        env["LOCALIZATION_ISSUE_TEXT"] = issue_text
        env["LOCALIZATION_ISSUE_COMMENTS"] = issue_comments
        env["LOCALIZATION_AGENT_PROMPT"] = agent_prompt
        env["LOCALIZATION_MINI_CONFIG_PATH"] = str(self.mini_config_path)
        env["MSWEA_MINI_CONFIG_PATH"] = str(self.mini_config_path)
        env["SWEBENCH_TRACE_PATH"] = str(self.args.trace_file)
        env["SWEBENCH_ISSUE_TITLE"] = issue_title
        env["SWEBENCH_ISSUE_BODY"] = issue_body
        env["SWEBENCH_ISSUE_TEXT"] = issue_text
        env["SWEBENCH_ISSUE_COMMENTS"] = issue_comments
        env["LOCALIZATION_ISSUE_MODE"] = self.args.issue_mode
        env["SWEBENCH_ISSUE_MODE"] = self.args.issue_mode

        return cmd, env

    @staticmethod
    def _pump_stream(stream: Any, source: str, output_queue: "queue.Queue[tuple[str, Optional[str]]]") -> None:
        try:
            for line in iter(stream.readline, ""):
                output_queue.put((source, line))
        finally:
            try:
                stream.close()
            except Exception:
                pass
            output_queue.put((source, None))

    @staticmethod
    def _should_suppress_stderr_line(line: str) -> bool:
        return "Warning: Input is not a terminal (fd=0)." in line

    @staticmethod
    def _terminate_process_tree(proc: subprocess.Popen[str], grace_seconds: float = 3.0) -> None:
        if proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None

        if pgid is not None:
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
            except Exception:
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
        except Exception:
            pass

    @staticmethod
    def _inject_auto_submit(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except OSError:
                try:
                    proc.send_signal(signal.SIGINT)
                except Exception:
                    pass

        stream = proc.stdin
        if stream is None:
            return
        try:
            # Ask mini to switch to human mode, then submit via the standard finish command.
            stream.write("/u\n")
            stream.write("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")
            stream.flush()
        except Exception:
            return

    def run(self) -> int:
        cmd, env = self._build_command_and_env()

        start = dt.datetime.now(dt.timezone.utc)
        error = ""
        stdout_parts: List[str] = []
        stderr_parts: List[str] = []
        usage_live: Dict[str, float] = {}
        timed_out = False
        valid_json_observed = False
        auto_submit_sent = False
        strict_predicted_files: Optional[List[str]] = None
        proc: Optional[subprocess.Popen[str]] = None

        line_queue: "queue.Queue[tuple[str, Optional[str]]]" = queue.Queue()
        stream_done = {"stdout": False, "stderr": False}
        recent_output_lines: List[str] = []

        try:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(self.args.workspace),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True,
                start_new_session=True,
            )
            if proc.stdout is None or proc.stderr is None:
                raise RuntimeError("failed to capture process output")

            t_out = threading.Thread(target=self._pump_stream, args=(proc.stdout, "stdout", line_queue), daemon=True)
            t_err = threading.Thread(target=self._pump_stream, args=(proc.stderr, "stderr", line_queue), daemon=True)
            t_out.start()
            t_err.start()

            started_monotonic = time.monotonic()
            next_usage_flush = started_monotonic + 1.0

            while True:
                now = time.monotonic()
                if now - started_monotonic > float(self.args.agent_timeout):
                    timed_out = True
                    self._terminate_process_tree(proc)
                    break

                try:
                    source, line = line_queue.get(timeout=0.2)
                except queue.Empty:
                    if proc.poll() is not None and stream_done["stdout"] and stream_done["stderr"]:
                        break

                    if usage_live and now >= next_usage_flush:
                        write_trace_usage(self.args.trace_file, usage_live)
                        next_usage_flush = now + 1.0
                    continue

                if line is None:
                    stream_done[source] = True
                    if proc.poll() is not None and stream_done["stdout"] and stream_done["stderr"]:
                        break
                    continue

                if source == "stdout":
                    stdout_parts.append(line)
                    print(line, end="")
                else:
                    if self._should_suppress_stderr_line(line):
                        continue
                    stderr_parts.append(line)
                    print(line, end="", file=sys.stderr)

                recent_output_lines.append(line)
                if len(recent_output_lines) > 80:
                    recent_output_lines = recent_output_lines[-80:]

                recent_runtime = runtime_log_segment("".join(recent_output_lines))
                strict_from_recent = validate_final_predicted_files(
                    extract_strict_predicted_files(recent_runtime),
                    self.args.workspace,
                )
                if strict_from_recent is not None:
                    strict_predicted_files = strict_from_recent
                    valid_json_observed = True
                    if not auto_submit_sent:
                        self._inject_auto_submit(proc)
                        auto_submit_sent = True

                line_usage = extract_usage_from_text(line)
                usage_live = merge_usage(usage_live, line_usage)
                if usage_live and now >= next_usage_flush:
                    write_trace_usage(self.args.trace_file, usage_live)
                    next_usage_flush = now + 1.0

            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)

            if valid_json_observed:
                try:
                    if proc.poll() is None:
                        proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._terminate_process_tree(proc)
                exit_code = 0
                error = ""
            else:
                exit_code = 124 if timed_out else int(proc.wait(timeout=5))

            if timed_out:
                error = f"timeout:{self.args.agent_timeout}s"
            elif exit_code != 0:
                error = f"mini_agent_exit_code:{exit_code}"

        except subprocess.TimeoutExpired:
            exit_code = 124
            error = f"timeout:{self.args.agent_timeout}s"
        except OSError as exc:
            exit_code = 1
            error = f"launch_error:{exc}"

        stdout_text = "".join(stdout_parts)
        stderr_text = "".join(stderr_parts)

        usage = dict(usage_live)
        combined_logs = "\n".join([stdout_text, stderr_text])
        usage = merge_usage(usage, extract_usage_from_text(combined_logs))
        traj_path = trajectory_path_from_logs(combined_logs)
        if traj_path is not None:
            usage = merge_usage(usage, extract_usage_from_trajectory(traj_path))

        duration_sec = (dt.datetime.now(dt.timezone.utc) - start).total_seconds()

        if strict_predicted_files is not None:
            predicted_files = strict_predicted_files
            if not timed_out and error.startswith("mini_agent_exit_code:"):
                exit_code = 0
                error = ""
        else:
            predicted_files = []
            if not timed_out and not error:
                exit_code = 1
                error = "invalid_or_missing_final_json:expected_predicted_files"

        step_events = extract_step_events_from_text(combined_logs)
        if step_events:
            usage["agent_steps"] = float(len(step_events))

        self.args.prediction_file.parent.mkdir(parents=True, exist_ok=True)
        self.args.prediction_file.write_text(
            json.dumps(
                {
                    "instance_id": self.args.instance_id,
                    "predicted_files": predicted_files,
                    "stdout_chars": len(stdout_text),
                    "stderr_chars": len(stderr_text),
                },
                ensure_ascii=True,
                indent=2,
            ),
            encoding="utf-8",
        )

        trace_payload = load_existing_trace(self.args.trace_file)
        trace_payload = append_trace_events(
            trace_payload,
            command=cmd,
            exit_code=exit_code,
            duration_sec=duration_sec,
            error=error,
            usage=usage,
            step_events=step_events,
        )

        self.args.trace_file.parent.mkdir(parents=True, exist_ok=True)
        self.args.trace_file.write_text(json.dumps(trace_payload, ensure_ascii=True, indent=2), encoding="utf-8")
        return exit_code
