"""
Run one function over chunks of work as orchestrator jobs.

parallel_map(function, chunks, shared, parallel) calls
function(**shared, **chunk) for each chunk in its own job and returns the
results in chunk order. shared (data frames, functions, settings) is
saved once and loaded by every job; data frames come back to the jobs as
lazy scans of the saved files.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Callable

from .. import config, logger
from ..serializable import SerializableDictionary
from .callers import run_function_list
from .from_python import FunctionFromPython
from .utilities import CallInputs, parallel_call_inputs

_FUNCTION = "__parallel_map_function__"
_CHUNKS = "__parallel_map_chunks__"


def parallel_map(
    function: Callable,
    chunks: list[dict],
    shared: dict | None = None,
    parallel: bool | CallInputs = True,
) -> list:
    """
    function(**shared, **chunk) for each chunk, each in its own orchestrator
    job (parallel: True = CallInputs.budget(), or a CallInputs), the results
    in chunk order. function and the results must be serializable
    (survey_kit's Serializable, with dill for anything else).
    """
    call_input = parallel_call_inputs(parallel) or CallInputs.budget()
    root = Path(
        f"{config.path_temp_files}/{next(tempfile._get_candidate_names())}"
    ).as_posix()
    path_shared = f"{root}_shared"
    SerializableDictionary(
        {**(shared or {}), _FUNCTION: function, _CHUNKS: list(chunks)}
    ).save(path=path_shared)

    paths = [f"{root}_{i}" for i in range(len(chunks))]
    function_list = [
        FunctionFromPython(
            function=_run_chunk,
            parameters=dict(path_shared=path_shared, chunk=i, path_result=path),
        )
        for i, path in enumerate(paths)
    ]
    try:
        run_function_list(function_list, call_input=call_input, run_all=True)
        missing = [
            i
            for i, path in enumerate(paths)
            if not os.path.isdir(f"{path}.{SerializableDictionary._save_suffix}")
        ]
        if missing:
            message = f"parallel_map: job(s) {missing} of {len(paths)} failed (no result saved) - see the job logs in {config.path_temp_files}"
            logger.error(message)
            raise RuntimeError(message)
        return [SerializableDictionary.load(path, delete=True)["result"] for path in paths]
    finally:
        SerializableDictionary.delete(path=path_shared)


def chunk_ranges(
    n_tasks: int, parallel: bool | CallInputs, tasks_per_job: int = 0
) -> list[range]:
    """
    0..n_tasks-1 split into consecutive ranges, one per job: tasks_per_job
    each if given, else one job for each that the budget runs at once
    (fewer, larger jobs, since each one pays to start Python and load the
    shared data).
    """
    if tasks_per_job <= 0:
        call_input = parallel_call_inputs(parallel) or CallInputs.budget()
        n_jobs = call_input.jobs_at_once(n_tasks)
        tasks_per_job = math.ceil(n_tasks / max(n_jobs, 1))
    return [
        range(start, min(start + tasks_per_job, n_tasks))
        for start in range(0, n_tasks, tasks_per_job)
    ]


def _run_chunk(path_shared: str, chunk: int, path_result: str) -> None:
    """One job: load the shared arguments, run its chunk, save the result."""
    shared = SerializableDictionary.load(path=path_shared)
    function = shared.pop(_FUNCTION)
    chunk_arguments = shared.pop(_CHUNKS)[chunk]
    result = function(**shared, **chunk_arguments)
    SerializableDictionary({"result": result}).save(path=path_result)
