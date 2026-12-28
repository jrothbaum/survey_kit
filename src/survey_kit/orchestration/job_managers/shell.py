from __future__ import annotations
from typing import TYPE_CHECKING

import os
import signal
import sys
import subprocess
import time
from pathlib import Path
from dataclasses import dataclass

from ..utilities import Languages
from ..call_status import State
from ._logs import read_and_delete as _read_and_delete
from ._memory import in_use_mb, job_environment

from ... import logger

if TYPE_CHECKING:
    from ..function import Function




@dataclass
class Handle:
    process: subprocess.Popen | None = None
    stdout_file: str = ""
    stderr_file: str = ""
    stdout_handle: object = None
    stderr_handle: object = None
    exit_code: int = 0
    killed_because: str = ""

    def memory_mb(self, limit: float = 0) -> float:
        """
        Resident memory of the job's whole process tree (0 once it's gone).
        If that's over the limit, without what's been freed (which takes
        longer to find out).
        """
        import psutil

        try:
            root = psutil.Process(self.process.pid)
            processes = [root] + root.children(recursive=True)
        except psutil.NoSuchProcess:
            return 0.0
        counted = {}
        for process in processes:
            try:
                counted[process.pid] = process.memory_info().rss / 2**20
            except psutil.NoSuchProcess:
                pass
        used = sum(counted.values())
        if used > limit:
            used = sum(in_use_mb(pid, mb) for pid, mb in counted.items())
        return used

    def kill(self, because: str) -> None:
        """Kill the job and everything it started (its own session / process group)."""
        self.killed_because = because
        pid = self.process.pid
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        else:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def poll(self) -> State:
        if self.process is None:
            return State.NOT_SET

        rc = self.process.poll()
        if rc is None:
            return State.IN_PROGRESS

        self.exit_code = rc

        try:
            self.stdout_handle.close()
            self.stderr_handle.close()
        except Exception:
            logger.error("Failed to close file handles")

        if self.exit_code == 0:
            return State.SUCCESS
        else:
            return State.FAILED

    def get_std_log(self) -> list[str]:
        stdout = _read_and_delete(self.stdout_file)
        stderr = _read_and_delete(self.stderr_file)
        if self.killed_because:
            stderr = f"KILLED: {self.killed_because}\n{stderr}"
        return [stdout, stderr]


@dataclass
class Executor:
    name = "shell"

    @staticmethod
    def command(function: Function) -> str:
        call_status = function.call_status

        if function.language == Languages.SAS:
            cmd = "sas " + call_status.callfile + " -log " + call_status.logfile
        elif function.language == Languages.Python:
            cmd = f"{sys.executable} " + call_status.callfile
        elif function.language == Languages.Stata:
            cmd = "stata-mp -q -b do " + call_status.callfile
        elif function.language == Languages.R:
            cmd = (
                'R CMD BATCH --no-save --quiet "'
                + call_status.callfile
                + '" "'
                + call_status.logfile
                + '"'
            )
        else:
            message = f"Shell execution not supported for {function.language}"
            logger.error(message)

        return cmd

    @staticmethod
    def submit(function: Function, testing: bool):
        call_status = function.call_status
        cmd = Executor.command(function)

        call_status.start_time = time.time()

        if not testing:
            call_status.stdout_file = Path(f"{call_status.callfile}.stdout").as_posix()
            call_status.stderr_file = Path(f"{call_status.callfile}.stderr").as_posix()

            stdout_handle = open(call_status.stdout_file, "w", encoding="utf-8")
            stderr_handle = open(call_status.stderr_file, "w", encoding="utf-8")

            #   Its own session / process group, so killing it reaches
            #       everything it starts, not just the shell
            if os.name == "nt":
                group = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            else:
                group = dict(start_new_session=True)
            with job_environment(call_status.call_input):
                process = subprocess.Popen(
                    cmd,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    text=True,
                    cwd=os.path.dirname(call_status.callfile),
                    shell=True,
                    **group,
                )

            call_status.handle = Handle(
                process=process,
                stdout_file=call_status.stdout_file,
                stderr_file=call_status.stderr_file,
                stdout_handle=stdout_handle,
                stderr_handle=stderr_handle,
            )
