from __future__ import annotations

import os
import importlib
import inspect
from copy import copy
from datetime import datetime, date
from enum import Enum

from .config import Config
from ..serializable import Serializable
from .. import logger


LINEBREAK = "\n"


class Languages(Enum):
    """
    Enumeration of supported programming languages for function execution.

    This enum defines the programming languages that can be used with the
    Function class for parallel or asynchronous execution. Each language
    has specific handling for code generation, execution, and logger.

    Options
    ----------
    - SAS
    - Python
    - Stata
    - R
    - Bash

    Examples
    --------
    >>> f = Function(language=Languages.Python, name="my_function")
    >>> f = Function(language=Languages.SAS, name="StandardizeCPS")
    """

    SAS = 0
    Python = 1
    Stata = 2
    R = 3
    Bash = 4  #  Just run a bash script and do nothing with it

    @classmethod
    def language_from_path(cls, path: str) -> Languages:
        if path.endswith(".py"):
            return Languages.Python
        elif path.endswith(".R"):
            return Languages.R
        elif path.endswith(".do") or path.endswith(".ado"):
            return Languages.Stata
        elif path.endswith(".sas"):
            return Languages.SAS
        elif path.endswith(".bash") or path.endswith(".sh"):
            return Languages.Bash
        else:
            message = f"Invalid file suffix ({path})"
            logger.error(message)
            raise Exception(message)


class CallTypes(Enum):
    """
    Enumeration of execution methods for function calls.

    This enum defines how functions should be executed, ranging from
    high-performance cluster jobs to local processing methods.

    Options
    ----------
    - PBS : PBS Pro job scheduler for cluster execution with resource allocation.
    - shell : Shell-based execution using subprocess calls.
    - multiprocessing : Python multiprocessing for parallel execution within a single node.
    - in_process : Direct execution within the current Python process.

    Examples
    --------
    >>> call_input = CallInputs(call_type=CallTypes.PBS, mem_in_mb=50000, n_cpu=4)
    >>> call_input = CallInputs(call_type=CallTypes.shell)
    """

    PBS = 0
    shell = 1
    multiprocessing = 2
    in_process = 3


class CallInputs(Serializable):
    def __init__(
        self,
        call_type: CallTypes = CallTypes.shell,
        check_every_x_seconds: float = 0.2,
        total_wait_seconds: int = 0,
        mem_in_mb: int = 5000,
        n_cpu: int = -1,
        process_limit: int = 0,
        max_mem_in_mb: int = 0,
        max_cpus: int = 0,
        enforce_mem: bool = False,
        return_freed_memory: bool = False,
    ):
        """
        How to run jobs: where, how many at once, and with what resources.

        For work split over one machine, CallInputs.budget() is simpler: it
        works out how many jobs run at once and how many CPUs each gets.

        Parameters
        ----------
        call_type : CallTypes, optional
            Where each job runs: CallTypes.shell (its own Python process, the
            default), CallTypes.multiprocessing, CallTypes.in_process (one
            after another in this process) or CallTypes.PBS (a PBS Pro
            cluster job).
        check_every_x_seconds : float, optional
            How often to check whether jobs have finished. Default is 0.2.
        total_wait_seconds : int, optional
            Stop waiting after this long and return. No new jobs start, but
            ones already running aren't stopped. Default is 0 (wait until
            everything has finished).
        mem_in_mb : int, optional
            Memory each job needs. A PBS job requests it; for other jobs it
            only matters with max_mem_in_mb (what the job counts for in the
            budget) or enforce_mem (what it may use). Default is 5000.
        n_cpu : int, optional
            CPUs for each job, which is also its thread limit. The default,
            -1, is 4 for PBS and 1 otherwise. 0 with max_cpus gives each job
            an equal share of max_cpus, as budget() does.
        process_limit : int, optional
            Most jobs to run at once. The default, 0, is as many as fit the
            budget (max_mem_in_mb, max_cpus) if there is one, and otherwise
            (Config().cpus - 1) // n_cpu, at least 1. PBS jobs are limited
            to about 10 at once, whatever this is.
        max_mem_in_mb, max_cpus : int, optional
            A budget for all the jobs running at once, PBS included: a job
            starts only when its mem_in_mb and n_cpu fit in what the running
            jobs leave. A job bigger than the whole budget is an error.
            Default is 0 (no limit).
        enforce_mem : bool, optional
            Kill a shell job, and everything it started, when it uses more
            than its mem_in_mb. Checked every check_every_x_seconds, so a
            short spike can be missed, and approximate: memory shared between
            processes counts in each. Without it mem_in_mb is only a promise
            (PBS does its own enforcing). Default is False.
        return_freed_memory : bool, optional
            Have polars give memory back to the computer as soon as it's freed,
            in shell and multiprocessing jobs. Otherwise polars before
            version 2 keeps it: the computer can take it back when it runs
            low, but it still shows as used by the job. (enforce_mem doesn't
            count it either way, on Linux.) Jobs can be a little slower. It
            does nothing on Windows. Default is False.

        Examples
        --------
        Share 8 GB among jobs that need up to 2.5 GB each (3 at once):

        >>> CallInputs.budget(max_mem_in_mb=8000, mem_per_job_mb=2500)

        Shell jobs with 2 CPUs each, at most 3 at once:

        >>> CallInputs(n_cpu=2, process_limit=3)

        A large PBS job:

        >>> CallInputs(call_type=CallTypes.PBS, mem_in_mb=100_000, n_cpu=8)
        """

        self.call_type = call_type
        self.check_every_x_seconds = check_every_x_seconds
        self.total_wait_seconds = total_wait_seconds

        self.mem_in_mb = mem_in_mb

        if n_cpu < 0:
            if self.call_type.value == CallTypes.PBS.value:
                n_cpu = 4
            elif self.call_type.value == CallTypes.shell.value:
                n_cpu = 1
            elif self.call_type.value == CallTypes.multiprocessing.value:
                n_cpu = 1
            elif self.call_type.value == CallTypes.in_process.value:
                #   Not relevant if in process
                #       Will only be used if not a python call
                n_cpu = 1

        self.n_cpu = n_cpu
        self.process_limit = process_limit
        self.max_mem_in_mb = max_mem_in_mb
        self.max_cpus = max_cpus
        self.enforce_mem = enforce_mem
        self.return_freed_memory = return_freed_memory

    @classmethod
    def budget(
        cls,
        max_cpus: int = 0,
        max_mem_in_mb: int = 0,
        mem_per_job_mb: int = 0,
        call_type: CallTypes = CallTypes.shell,
        enforce_mem: bool | None = None,
        return_freed_memory: bool = False,
    ) -> CallInputs:
        """
        Split this machine's CPUs and memory among the jobs.

        As many jobs run at once as fit: no more than there are jobs, than
        max_cpus, or than max_mem_in_mb // mem_per_job_mb. The CPUs are split
        evenly among them, and each job's share is its thread limit.

        Parameters
        ----------
        max_cpus : int, optional
            CPUs for everything at once. 0 (default) = Config().cpus.
        max_mem_in_mb : int, optional
            Memory for everything at once. 0 (default) = no limit.
        mem_per_job_mb : int, optional
            Memory each job may use. Needed with max_mem_in_mb.
        call_type : CallTypes, optional
            How jobs run. Default shell.
        enforce_mem : bool | None, optional
            Kill a shell job that uses more than mem_per_job_mb. The default,
            None, does so when mem_per_job_mb is given.
        return_freed_memory : bool, optional
            Have polars give memory back as soon as it's freed (see CallInputs).
            Default is False.

        Examples
        --------
        On 16 CPUs, 3 jobs at once with 5 CPUs each:

        >>> CallInputs.budget(max_mem_in_mb=8000, mem_per_job_mb=2500)
        """
        if max_mem_in_mb and not mem_per_job_mb:
            raise ValueError("CallInputs.budget: max_mem_in_mb needs mem_per_job_mb")
        return cls(
            call_type=call_type,
            n_cpu=0,
            mem_in_mb=mem_per_job_mb or 5000,
            max_cpus=max_cpus or Config().cpus,
            max_mem_in_mb=max_mem_in_mb,
            enforce_mem=bool(mem_per_job_mb) if enforce_mem is None else enforce_mem,
            return_freed_memory=return_freed_memory,
        )

    @property
    def shares_cpus(self) -> bool:
        """n_cpu=0 with a CPU budget: each job gets an equal share (see budget)."""
        return self.n_cpu == 0 and bool(getattr(self, "max_cpus", 0))

    def split_budget(self, n_jobs: int) -> CallInputs:
        """
        For shares_cpus: a copy with n_cpu set for running n_jobs (the jobs
        that can start together) - capped by the CPUs and memory budget.
        """
        if not self.shares_cpus:
            return self
        at_once = self.jobs_at_once(n_jobs)
        split = self.set_cpus(max(self.max_cpus // at_once, 1))
        logger.info(f"Budget: {at_once} job(s) at a time, {split.n_cpu} CPU(s) each")
        return split

    def jobs_at_once(self, n_jobs: int) -> int:
        """
        How many of n_jobs run at a time: with shares_cpus, capped by the
        CPUs and memory budget; otherwise one per n_cpu CPUs of Config().cpus.
        """
        if self.shares_cpus:
            at_once = min(max(n_jobs, 1), self.max_cpus)
            if self.max_mem_in_mb:
                at_once = min(at_once, max(self.max_mem_in_mb // self.mem_in_mb, 1))
            return at_once
        return max(min(n_jobs, Config().cpus // max(self.n_cpu, 1)), 1)

    @property
    def has_budget(self) -> bool:
        return bool(getattr(self, "max_mem_in_mb", 0) or getattr(self, "max_cpus", 0))

    def set_cpus(self, n_cpu: int) -> CallInputs:
        self = copy(self)
        self.n_cpu = n_cpu
        return self

    def set_mem(self, mem_in_mb: int) -> CallInputs:
        self = copy(self)
        self.mem_in_mb = mem_in_mb
        return self

    def __str__(self):
        return convert_to_constructor(self)

    @property
    def is_in_process(self):
        return self.call_type == CallTypes.in_process


def parallel_call_inputs(parallel: bool | CallInputs | None) -> CallInputs | None:
    """
    The one way survey_kit takes parallel settings: False/None = run in
    this process, True = CallInputs.budget() (the whole machine, shared
    among the jobs), or a CallInputs as given.
    """
    if isinstance(parallel, CallInputs):
        return parallel
    return CallInputs.budget() if parallel else None


class DefaultCallInputs:
    """
    Pre-configured CallInputs instances for common use cases.

    This class provides convenient defaults for different computational
    workloads, automatically selecting appropriate execution methods
    and resource allocations based on system capabilities.

    Attributes
    ----------
    small : CallInputs
        Configuration for small jobs. Uses shell execution on systems
        with sufficient RAM, PBS with 25GB RAM otherwise.
    medium : CallInputs
        Configuration for medium jobs. PBS execution with 50GB RAM, 4 n_cpu.
    big : CallInputs
        Configuration for large jobs. PBS execution with 150GB RAM, 8 n_cpu.
    verybig : CallInputs
        Configuration for very large jobs. PBS execution with 250GB RAM, 8 n_cpu.
    huge : CallInputs
        Configuration for huge jobs. PBS execution with 400GB RAM, 8 n_cpu.
    veryhuge : CallInputs
        Configuration for huge jobs. PBS execution with 600GB RAM, 12 n_cpu.
    Examples
    --------
    >>> f = FunctionFromPython(function=my_function, call_input=DefaultCallInputs.big)
    >>> RunFunctionList(function_list, call_input=DefaultCallInputs.medium)

    """

    ram = Config().mem_in_mb

    if ram is None:
        ram = 0

    if ram < 25000:
        #       Really small, don't do a separate job, just run here
        small = CallInputs(call_type=CallTypes.PBS, mem_in_mb=25000, n_cpu=4)
    else:
        #       Really small, don't do a separate job, just run here
        small = CallInputs(call_type=CallTypes.shell)

    #       Medium, don't ask for THAT much RAM
    medium = CallInputs(call_type=CallTypes.PBS, mem_in_mb=50000, n_cpu=4)
    #       Big - more RAM
    big = CallInputs(call_type=CallTypes.PBS, mem_in_mb=150000, n_cpu=8)
    #       Really Big - tons of RAM
    verybig = CallInputs(call_type=CallTypes.PBS, mem_in_mb=250000, n_cpu=8)

    #       Huge - tons of RAM
    huge = CallInputs(call_type=CallTypes.PBS, mem_in_mb=400000, n_cpu=8)

    #       Biggest..
    veryhuge = CallInputs(call_type=CallTypes.PBS, mem_in_mb=600000, n_cpu=12)


class UpdateParams(Serializable):
    """
    Configuration for determining when functions need to be executed.

    UpdateParams controls the logic for deciding which functions in a
    dependency graph should be executed, based on various criteria like
    file timestamps, explicit lists, and dependency changes.

    Parameters
    ----------
    update_run : bool, optional
        Whether to check if functions need updating. If False, no functions
        will be automatically set to run. Default is True.
    update_by_date : bool, optional
        Check file timestamps to determine if inputs are newer than outputs.
        Default is False.
    update_older_than : datetime | date, optional
        Update if an output file is older than this date/datetime limit.
        Default is None (do not update based on this).
    update_by_output : list, optional
        List of specific output files that should trigger re-execution.
        Default is None (empty list).
    update_by_function_name : list, optional
        List of specific function names that should be re-executed.
        Default is None (empty list).
    update_by_used_file_list : bool, optional
        Check if the list of input files has changed since last execution.
        Default is False.



    Examples
    --------
    Basic update configuration:

    >>> update = UpdateParams(
    ...     update_by_date=True,
    ...     update_by_used_file_list=True
    ... )

    Force specific functions to run:

    >>> update = UpdateParams(
    ...     update_by_function_name=["load_data", "process_results"],
    ...     update_by_output=["/data/critical_output.parquet"]
    ... )

    Disable all automatic updates:

    >>> update = UpdateParams(update_run=False)

    Notes
    -----
    Multiple update criteria can be combined. If any criterion is met,
    the function will be set to run. The update_run flag provides a
    master switch to disable all automatic update checking.
    """

    def __init__(
        self,
        update_run: bool = True,
        update_by_date: bool = False,
        update_older_than: datetime | date | None = None,
        update_by_output: list = None,
        update_by_function_name: list = None,
        update_by_used_file_list: bool = False,
    ):
        if update_by_output is None:
            update_by_output = []
        if update_by_function_name is None:
            update_by_function_name = []

        self.update_run = update_run
        self.update_by_output = update_by_output
        self.update_by_function_name = update_by_function_name
        self.update_by_date = update_by_date
        self.update_by_used_file_list = update_by_used_file_list

        if type(update_older_than) is date:
            update_older_than = datetime(
                update_older_than.year, update_older_than.month, update_older_than.day
            )
        self.update_older_than = update_older_than


def convert_to_constructor(item, from_init: bool = False):
    constructor = item.__class__.__name__ + "("
    add_comma = False

    if from_init:
        signature = inspect.signature(item.__init__)

        for keyi in signature.parameters.keys():
            if hasattr(item, keyi):
                attr = [keyi, getattr(item, keyi)]
                if add_comma:
                    constructor += ","

                if type(attr[1]) is str:
                    constructor += attr[0] + "='" + str(attr[1]) + "'"
                else:
                    constructor += attr[0] + "=" + str(attr[1])

                add_comma = True

    else:
        for attr in inspect.getmembers(item):
            if not attr[0].startswith("_") and not inspect.ismethod(attr[1]):
                if add_comma:
                    constructor += ","

                if type(attr[1]) is str:
                    constructor += attr[0] + "='" + str(attr[1]) + "'"
                else:
                    constructor += attr[0] + "=" + str(attr[1])

                add_comma = True
    constructor += ")"

    return constructor


class FileLoaderUtilities:
    """
    Class that holds parameters that determine what happens and is returned
    from file loaders

    args:
        obss: int, optional
            If > 0, load a subset of observations.
            Default is 0.

        run: bool, optional
            Should this be run to return or save data or return
            a :class:`~.function.Function`
            Default is True.
        return_data: bool, optional
            Do I need to load the data after the function?
            (No if you're just saving the file)
        track_outputs, optional
            When returning a :class:`~.function.Function`, include a list of inputs and outputs
            in it.
            Default is True
        testing, boolean, optional
            Do not run the function, but instead save a tempfile in
            /TempFiles in the data root
            Default is False
    """

    def __init__(
        self,
        obs: int = 0,
        run: bool = True,
        return_data: bool = True,
        track_outputs: bool = True,
        testing: bool = False,
    ):
        self.obs = obs
        self.run = run
        self.return_data = return_data
        self.track_outputs = track_outputs
        self.testing = testing

    def __str__(self):
        return convert_to_constructor(self)


def load_utility(
    path_full: str = "",
    file: str = "",
    folder: str = "",
    existing_utilities: dict | None = None,
    module_only=False,
):
    if existing_utilities is None:
        existing_utilities = {}

    if path_full != "":
        folder = os.path.dirname(path_full)
        file = os.path.basename(path_full)

    if file.endswith(".py"):
        file = file[0 : len(file) - 3]
    spec = importlib.util.spec_from_file_location(
        file, os.path.normpath(f"{folder}/{file}.py")
    )

    existing_utilities[file] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(existing_utilities[file])

    if module_only:
        return existing_utilities[file]
    else:
        return existing_utilities
