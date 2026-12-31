"""
tune=True for several variables: a few at a time, each in its own process.

LightGBM and the others get little out of more than a few CPUs, so 4 variables with 4 CPUs
each finish sooner than one after another with 16. How many run at once is limited by the
CPUs and memory that the run may use. Every variable has its own seed, so the settings
that are chosen don't depend on it.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

import narwhals as nw
import psutil

from ... import logger
from ...orchestration.callers import run_function_list
from ...orchestration.config import Config
from ...orchestration.from_python import FunctionFromPython
from ...orchestration.utilities import CallInputs, CallTypes
from ...serializable import Serializable
from ...utilities.inputs import create_folders_if_needed
from ...utilities.logging import SurveyKitLoggingFileHandler, SurveyKitLoggingFormatting
from ...utilities.random import generate_seed, get_random_state, set_random_state, set_seed
from .progress import Console, elapsed
from .tuning import load_tuned_params

if TYPE_CHECKING:
    from ..srmi import SRMI
    from ..variable import Variable

#   Fewer CPUs than this for each variable isn't faster
CPUS_EACH = 3


def tune(srmi: SRMI, console: Console) -> None:
    """Choose the settings of every variable with tune=True, unless they're saved already."""
    #   Once per impute_var: its passes (e.g. shared_value's draws) share one saved result
    first = {}
    for i, v in enumerate(srmi.variables):
        first.setdefault(v.impute_var, i)
    needed = [i for i in first.values() if _needed(srmi, srmi.variables[i])]
    if not needed:
        return

    state = get_random_state()
    seeds = {i: generate_seed() for i in needed}
    names = ", ".join(srmi.variables[i].impute_var for i in needed)
    call_input = _call_input(srmi, len(needed))
    console.say(
        f"Choosing model settings (tune=True) for: {names}"
        + (f" ({call_input.process_limit} at a time)" if call_input is not None else "")
    )
    start = time.time()
    left = needed if call_input is None else _in_jobs(srmi, console, needed, seeds, call_input)
    for i in left:
        _tune_one(srmi, i, seeds[i])
    if len(needed) > 1:
        console.say(f"  Settings chosen ({elapsed(time.time() - start)})")
    #   So the rest of the run is the same with saved settings
    set_random_state(state)


def _needed(srmi: SRMI, variable: Variable) -> bool:
    p = variable.parameters
    if not p.get("tune") or p.get("tuner") is None:
        return False
    if p.get("tune_overwrite"):
        return True
    return any(load_tuned_params(v.path_tuned()) is None for v in srmi._impute_for_tuning(variable).tuned_variables())


def _tune_one(srmi: SRMI, i: int, seed: int) -> None:
    set_seed(seed)
    srmi._preprocess_tune(srmi.variables[i])


def _call_input(srmi: SRMI, n: int) -> CallInputs | None:
    """How to run the jobs. None: one after another, in this process."""
    given = srmi.parallel.call_inputs
    if not srmi.parallel.enabled or srmi.parallel.testing or given is None:
        return None
    if given.call_type.value not in (CallTypes.shell.value, CallTypes.multiprocessing.value):
        return None
    cpus = given.max_cpus or Config().cpus
    #   Python and its packages, and several copies of the data: as LightGBM's, for each fold ...
    memory = 400 + int(8 * nw.from_native(srmi.df).lazy().collect().estimated_size("mb"))
    #   ... which has to fit in the run's memory, or else half of what's free
    available = given.max_mem_in_mb or psutil.virtual_memory().available // 2**20 // 2
    at_once = min(n, cpus // CPUS_EACH, available // memory)
    if at_once < 2:
        return None
    return CallInputs(
        call_type=given.call_type, n_cpu=cpus // at_once, process_limit=at_once,
        mem_in_mb=memory, max_mem_in_mb=available, enforce_mem=given.enforce_mem,
        return_freed_memory=given.return_freed_memory,
    )  # fmt: skip


def _in_jobs(srmi: SRMI, console: Console, needed: list[int], seeds: dict[int, int], call_input: CallInputs) -> list[int]:
    """Tune them in other processes. Returns the ones that didn't finish."""
    folder = Path(srmi.storage.path_model) / "tuning_jobs"
    logs = f"{srmi.path_logs}/tuning"
    create_folders_if_needed([folder.as_posix(), logs], quietly=True)
    done = {i: folder / f"{i}.done" for i in needed}
    for path in done.values():
        path.unlink(missing_ok=True)
    #   (not SRMI.save(), which would look like a run that's been set up)
    Serializable.save(srmi, f"{folder.as_posix()}/SRMI")

    start, said = time.time(), [0]

    def progress() -> dict:
        n = sum(path.exists() for path in done.values())
        #   About every 10%
        if n < len(needed) and n * 10 // len(needed) > said[0] * 10 // len(needed):
            console.say(f"  {n} of {len(needed)} done ({elapsed(time.time() - start)})")
            said[0] = n
        return {}

    try:
        run_function_list(
            function_list=[
                FunctionFromPython(
                    function=tune_in_job,
                    parameters=dict(
                        path=folder.as_posix(), i=i, seed=seeds[i], path_done=done[i].as_posix(),
                        path_log=f"{logs}/{srmi.variables[i].impute_var}.log",
                        #   A continued run tunes on the first implicate's data (-1: load none)
                        implicate=1 if srmi.is_continuing_srmi else -1,
                    ),
                )
                for i in needed
            ],
            call_input=call_input,
            run_all=True,
            function_check_every=progress,
            params_check_every={},
        )  # fmt: skip
        left = [i for i in needed if not done[i].exists()]
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if left:
        names = ", ".join(srmi.variables[i].impute_var for i in left)
        logger.info(f"Tuning again in this process, as the job didn't finish: {names}. The logs are in {logs}")
    return left


def tune_in_job(path: str, i: int, seed: int, path_done: str, path_log: str, implicate: int) -> None:
    from ..srmi import SRMI

    log = SurveyKitLoggingFileHandler(path_log, mode="w", encoding="utf-8")
    log.setFormatter(SurveyKitLoggingFormatting())
    logger.addHandler(log)
    try:
        _tune_one(SRMI.load(path, implicate_number=implicate), i, seed)
        Path(path_done).touch()
    except Exception:
        logger.exception("Tuning failed")
        raise
    finally:
        logger.removeHandler(log)
        log.close()
