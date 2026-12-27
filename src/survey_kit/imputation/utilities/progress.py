"""What a run prints: with SRMI(verbose=False), progress lines and warnings instead of the full log."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from ... import logger
from ...utilities.logging import (
    SurveyKitLoggingFileHandler,
    SurveyKitLoggingFormatting,
    SurveyKitLoggingStreamHandler,
)


def progress_file(path_logs: str) -> Path:
    """Where an implicate (often in another process) keeps the number of iterations it has finished."""
    return Path(path_logs) / "iterations_done.txt"


def iterations_done(path_logs: str) -> int:
    try:
        return int(progress_file(path_logs).read_text())
    except (OSError, ValueError):
        #   Not started, or being written right now
        return 0


def elapsed(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


class Console:
    """
    survey_kit's console output during a run.

    Inside `with Console(verbose=False) as console:`, only warnings and
    console.say() reach the console. Other handlers of the survey_kit logger
    (a file, say) still get everything, and so does path_log, if it's given.
    With verbose=True, nothing changes.
    """

    def __init__(self, verbose: bool, path_log: str = ""):
        self.verbose = verbose
        self.path_log = path_log

    def __enter__(self) -> Console:
        self.levels = []
        self.file = None
        if not self.verbose:
            self.levels = [
                (handler, handler.level)
                for handler in logger.handlers
                if isinstance(handler, SurveyKitLoggingStreamHandler)
            ]
            if self.path_log:
                self.file = SurveyKitLoggingFileHandler(self.path_log, mode="a", encoding="utf-8")
                self.file.setFormatter(SurveyKitLoggingFormatting())
                logger.addHandler(self.file)
        self._quiet()
        return self

    def __exit__(self, *args) -> None:
        self._restore()
        if self.file is not None:
            logger.removeHandler(self.file)
            self.file.close()

    def _quiet(self) -> None:
        for handler, level in self.levels:
            handler.setLevel(max(level, logging.WARNING))

    def _restore(self) -> None:
        for handler, level in self.levels:
            handler.setLevel(level)

    def say(self, message: str) -> None:
        self._restore()
        logger.info(message)
        self._quiet()


class Progress:
    """Says how many iterations are done, each time every implicate could have finished one more."""

    def __init__(self, console: Console, paths_logs: list[str], n_iterations: int):
        self.console = console
        self.paths_logs = paths_logs
        self.n_iterations = n_iterations
        self.start = time.time()
        self.done = self._count()

    def _count(self) -> int:
        return sum(min(iterations_done(path), self.n_iterations) for path in self.paths_logs)

    def update(self) -> dict:
        """(Returns the arguments for the next call, as run_function_list's function_check_every does.)"""
        n_implicates = len(self.paths_logs)
        done = self._count()
        if done // n_implicates > self.done // n_implicates:
            self.console.say(
                f"  {done} of {n_implicates * self.n_iterations} iterations done "
                f"({elapsed(time.time() - self.start)})"
            )
            self.done = done
        return {}
