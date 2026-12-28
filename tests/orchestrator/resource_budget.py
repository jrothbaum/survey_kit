"""
CallInputs(max_mem_in_mb=, max_cpus=): the tracker starts a job only when
the running jobs' declared mem_in_mb / n_cpu plus its own fit the budget.

Dummy shell jobs hold their declared memory for a few seconds and record
when they ran (and their thread limit). From those intervals:
  1. memory-bound: 100 MB jobs under a 300 MB budget - 3 at a time, never more
  2. CPU-bound: 4-CPU jobs under an 8-CPU budget - 2 at a time; each job
     sees n_cpu as its thread limit
     (2b: with no budget, jobs that each want every CPU run one at a time -
     their process limit rounded down to 0, which meant no limit)
  3. mixed sizes (per-function call inputs): the declared memory running at
     once never exceeds the budget
  4. a job bigger than the whole budget raises instead of waiting forever
  5. CallInputs.budget: run_function_list splits the CPUs among the jobs
     that can start together (capped by memory); each job sees its share
     as its thread limit. parallel=True/CallInputs settings resolve to it.
  6. enforce_mem: a job using more than its mem_in_mb is killed - with
     everything it started (its shell and python) - and marked failed
     (6b: not for memory that it's given back, which Linux still counts
     until it needs it; and return_freed_memory=True is for the jobs only)
  7. SRMI end to end: parallel=CallInputs.budget(...) runs the implicates
     as shell jobs, 2 at a time, and they complete
"""

import json
import os
import shutil
import sys
import time

from survey_kit import config, logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.orchestration.callers import run_function_list
from survey_kit.orchestration.from_decorator import as_function
from survey_kit.orchestration.utilities import CallInputs, CallTypes, parallel_call_inputs

path = f"{config.path_temp_files}/py_resource_budget"


@as_function(inputs_as_dictionary=False)
def hold(i: int, mb: int, seconds: float, path: str) -> None:
    import psutil

    start = time.time()
    me = psutil.Process()
    with open(f"{path}/{i}.pids", "w") as f:
        json.dump([me.pid] + [p.pid for p in me.parents()[:1]], f)
    block = bytearray(mb * 1024 * 1024)
    #   Touch every page, so the memory is resident (bytearray is zero-filled lazily)
    for k in range(0, len(block), 4096):
        block[k] = 1
    time.sleep(seconds)
    with open(f"{path}/{i}.json", "w") as f:
        json.dump(
            dict(start=start, end=time.time(), mb=mb, threads=os.environ.get("OMP_NUM_THREADS")),
            f,
        )
    del block


@as_function(inputs_as_dictionary=False)
def give_back(mb: int, seconds: float, path: str) -> None:
    import mmap

    import psutil

    block = mmap.mmap(-1, mb * 1024 * 1024, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    #   (a little at a time, so it's never over its limit)
    step = 50 * 1024 * 1024
    for start in range(0, len(block), step):
        block[start : start + step] = b"1" * step
        #   (8: MADV_FREE on Linux, which some builds of Python leave out)
        block.madvise(getattr(mmap, "MADV_FREE", 8), start, step)
    time.sleep(seconds)
    with open(f"{path}/given_back.json", "w") as f:
        json.dump(
            dict(counted=psutil.Process().memory_info().rss / 2**20, setting=os.environ.get("_RJEM_MALLOC_CONF")), f
        )


def run(
    sizes: list[tuple[int, int]], budget: CallInputs, per_function: bool = False, use_mb: int = 0
) -> list[dict]:
    """sizes: (mem_in_mb, n_cpu) per job; use_mb: what each job really holds (default its mem_in_mb). Returns each job's record."""
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    jobs = [
        hold.as_function(
            i=i, mb=use_mb or mb, seconds=3, path=path,
            call_input=CallInputs(call_type=CallTypes.shell, mem_in_mb=mb, n_cpu=cpus),
        )
        for i, (mb, cpus) in enumerate(sizes)
    ]
    run_function_list(jobs, run_all=True, call_input=budget, use_function_call_inputs=per_function)
    if use_mb:
        return jobs
    out = []
    for i in range(len(sizes)):
        with open(f"{path}/{i}.json") as f:
            out.append(json.load(f))
    return out


def peak(records: list[dict], key=None) -> float:
    """Most running at once (or the largest sum of key over them)."""
    events = sorted(
        [(r["start"], 1, r) for r in records] + [(r["end"], -1, r) for r in records],
        key=lambda e: (e[0], e[1]),
    )
    now = best = 0
    for _, step, r in events:
        now += step * (r[key] if key else 1)
        best = max(best, now)
    return best


def main():
    #   Only here, not at import: each job imports this file to find hold(),
    #       and test code at import would run in every job (and start more)
    failures = []


    def check(cond, message):
        if not cond:
            failures.append(message)
            logger.error(f"FAIL: {message}")


    #   1) memory-bound
    records = run([(100, 1)] * 6, CallInputs(call_type=CallTypes.shell, mem_in_mb=100, n_cpu=1, max_mem_in_mb=300))
    logger.info(f"1) memory-bound: {peak(records)} at once")
    check(peak(records) == 3, f"memory-bound: {peak(records)} at once, expected 3")

    #   2) CPU-bound
    records = run([(50, 4)] * 4, CallInputs(call_type=CallTypes.shell, mem_in_mb=50, n_cpu=4, max_cpus=8))
    logger.info(f"2) CPU-bound: {peak(records)} at once, threads {[r['threads'] for r in records]}")
    check(peak(records) == 2, f"CPU-bound: {peak(records)} at once, expected 2")
    check(all(r["threads"] == "4" for r in records), "jobs don't see n_cpu=4 as their thread limit")

    #   2b) no budget, every CPU for each job
    records = run([(50, config.cpus)] * 2, CallInputs(call_type=CallTypes.shell, mem_in_mb=50, n_cpu=config.cpus))
    logger.info(f"2b) whole-machine jobs: {peak(records)} at once")
    check(peak(records) == 1, f"whole-machine jobs: {peak(records)} at once, expected 1")

    #   3) mixed sizes
    sizes = [(200, 1), (50, 1), (50, 1), (150, 1), (100, 1), (50, 1)]
    records = run(sizes, CallInputs(call_type=CallTypes.shell, max_mem_in_mb=300), per_function=True)
    logger.info(f"3) mixed: peak {peak(records, 'mb')} MB declared at once, {peak(records)} jobs")
    check(peak(records, "mb") <= 300, f"mixed: {peak(records, 'mb')} MB at once > 300")
    check(peak(records) >= 2, "mixed: never ran two at once")

    #   4) too big on its own
    try:
        run([(400, 1)], CallInputs(call_type=CallTypes.shell, mem_in_mb=400, max_mem_in_mb=300))
        check(False, "a job over the whole budget didn't raise")
    except ValueError as error:
        logger.info(f"4) too big: {error}")

    #   5) CallInputs.budget: the split
    ci = CallInputs.budget(max_cpus=16, max_mem_in_mb=6000, mem_per_job_mb=2000).split_budget(5)
    check((ci.n_cpu, ci.mem_in_mb, ci.max_mem_in_mb, ci.enforce_mem) == (5, 2000, 6000, True), f"budget split: {ci}")
    check(CallInputs.budget(max_cpus=8).split_budget(2).n_cpu == 4, "CPU-only budget split")
    check(parallel_call_inputs(True).shares_cpus and parallel_call_inputs(False) is None, "parallel=True/False")
    check(SRMI.Parallel.from_setting(ci).call_inputs is ci and not SRMI.Parallel.from_setting(False).enabled, "SRMI parallel setting")
    #       ... and in a run: 4 jobs ready at once under 8 CPUs - 4 at a time, 2 threads each
    records = run([(50, 1)] * 4, CallInputs.budget(max_cpus=8))
    logger.info(f"5) budget: {peak(records)} at once, threads {[r['threads'] for r in records]}")
    check(peak(records) == 4, f"budget run: {peak(records)} at once, expected 4")
    check(all(r["threads"] == "2" for r in records), "budget run: jobs don't see their 2-CPU share")

    #   6) enforce_mem: declares 300 MB (a worker's python + imports alone is
    #       ~200 MB), holds 400 MB more
    import psutil
    from survey_kit.orchestration.call_status import State

    jobs = run(
        [(300, 1)],
        CallInputs(call_type=CallTypes.shell, mem_in_mb=300, max_mem_in_mb=600, enforce_mem=True),
        use_mb=400,
    )
    with open(f"{path}/0.pids") as f:
        pids = json.load(f)
    #   The kill takes a moment to finish: wait up to 10 seconds for the
    #       processes to exit (an exited, not yet reaped one counts as gone)
    def _running(pid):
        try:
            return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    deadline = time.time() + 10
    alive = [pid for pid in pids if _running(pid)]
    while alive and time.time() < deadline:
        time.sleep(0.2)
        alive = [pid for pid in alive if _running(pid)]
    status = jobs[0].call_status
    logger.info(f"6) enforce_mem: state {status.state}, stderr {status.stderr[:80]!r}, left running {alive}")
    check(status.state == State.FAILED, f"over-memory job not failed: {status.state}")
    check("KILLED" in status.stderr, "over-memory job's log doesn't say it was killed")
    check(not os.path.exists(f"{path}/0.json"), "over-memory job ran to the end")
    check(not alive, f"processes left running after the kill: {alive}")

    #   6b) twice its limit, but given back
    if sys.platform == "linux":
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)
        ours = os.environ.get("_RJEM_MALLOC_CONF")
        for call_type, give in [(CallTypes.shell, False), (CallTypes.shell, True), (CallTypes.multiprocessing, True)]:
            limit = CallInputs.budget(
                max_mem_in_mb=700, mem_per_job_mb=600, call_type=call_type, return_freed_memory=give
            )
            job = give_back.as_function(mb=1000, seconds=2, path=path, call_input=limit)
            run_function_list([job], run_all=True, call_input=limit)
            check(job.call_status.state == State.SUCCESS, f"killed for memory it gave back: {job.call_status.stderr[:200]}")
            with open(f"{path}/given_back.json") as f:
                found = json.load(f)
            logger.info(f"6b) given back, {call_type.name}, return_freed_memory={give}: {found}")
            check(found["counted"] > 1000, f"6b doesn't test anything: {found}")
            check((found["setting"] or "").endswith("muzzy_decay_ms:0") == give, f"return_freed_memory={give}: {found}")
            check(os.environ.get("_RJEM_MALLOC_CONF") == ours, "return_freed_memory changed this process's environment")
            os.remove(f"{path}/given_back.json")

    #   7) SRMI in parallel, with a budget
    import narwhals as nw
    import polars as pl
    from survey_kit.imputation.parameters import Parameters
    from survey_kit.imputation.variable import Variable
    from survey_kit.utilities.random import RandomNumberGenerator, set_seed

    set_seed(7)
    rng = RandomNumberGenerator()
    x = rng.normal(size=2000)
    y = 1 + x + rng.normal(size=2000)
    df = pl.DataFrame({"id": range(2000), "x": x, "y": y}).with_columns(
        pl.when(pl.Series(rng.random(2000) < 0.3)).then(None).otherwise(pl.col("y")).alias("y")
    )
    srmi = SRMI(
        df=df,
        variables=[Variable(impute_var="y", model=["x"], modeltype=Variable.ModelType.Regression,
                            parameters=Parameters.Regression(model=Parameters.RegressionModel.OLS))],
        index=["id"],
        replication=SRMI.Replication(n_implicates=3, n_iterations=2, seed=7),
        parallel=CallInputs.budget(max_cpus=4, max_mem_in_mb=3000, mem_per_job_mb=1500),
        bootstrap=SRMI.Bootstrap(enabled=False),
        storage=SRMI.Storage(path_model=f"{path}_srmi", force_start=True),
    )
    ci = srmi.parallel.call_inputs.split_budget(srmi.replication.n_implicates)
    srmi.run()
    nulls = [nw.from_native(d).lazy().collect()["y"].null_count() for d in srmi.df_implicates]
    logger.info(f"7) SRMI parallel: {ci.n_cpu} CPUs each; nulls {nulls}")
    check(ci.n_cpu == 2, f"SRMI parallel split: {ci}")
    check(len(nulls) == 3 and all(n == 0 for n in nulls), f"SRMI parallel implicates: nulls {nulls}")

    if failures:
        raise AssertionError("\n".join(failures))
    logger.info("resource_budget: all checks passed")


if __name__ == "__main__":
    main()
