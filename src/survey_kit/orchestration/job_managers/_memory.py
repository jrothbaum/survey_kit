"""Memory of the jobs that are started."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..utilities import CallInputs

#   Polars' allocator (jemalloc) reads this as polars is loaded. Polars puts its
#       own settings ahead of what's there, and the last one counts. Its
#       own muzzy_decay_ms is -1 before polars 2 (it keeps what's freed, marked
#       as free for Linux to take back, but still counted as the process's)
_ALLOCATOR_SETTINGS = "_RJEM_MALLOC_CONF"


@contextmanager
def job_environment(call_input: CallInputs):
    """The environment for a job that's started inside it, for CallInputs(return_freed_memory=True)."""
    #   (one that was saved before there was a return_freed_memory)
    if not getattr(call_input, "return_freed_memory", False):
        yield
        return
    before = os.environ.get(_ALLOCATOR_SETTINGS)
    os.environ[_ALLOCATOR_SETTINGS] = ",".join(s for s in (before, "muzzy_decay_ms:0") if s)
    try:
        yield
    finally:
        if before is None:
            del os.environ[_ALLOCATOR_SETTINGS]
        else:
            os.environ[_ALLOCATOR_SETTINGS] = before


def freed_mb(pid: int) -> float:
    """What's counted as the process's memory, but is free for Linux to take. 0 if we can't tell."""
    try:
        with open(f"/proc/{pid}/smaps_rollup", encoding="utf-8") as f:
            return sum(int(line.split()[1]) for line in f if line.startswith("LazyFree:")) / 1024
    except OSError:
        #   (not Linux, or the process is gone)
        return 0.0
