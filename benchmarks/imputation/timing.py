"""
Time imputation (only) with the whole computer, as a user would run it: one
method at a time, nothing else running. survey_kit with its default parallel
settings, and mice as mice().

    uv run python benchmarks/imputation/timing.py --n 5000 --reps 2 \\
        --methods pmm mice_expert

mice's time leaves out starting R and passing the data; survey_kit's includes
starting its worker processes. Peak memory is every process of the method's
(PSS, so shared pages count once): for survey_kit with this script's own, for
mice only R's.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import polars as pl
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))

import scenarios_work as design  # noqa: E402
from population import load_population  # noqa: E402

from survey_kit.imputation.srmi import SRMI  # noqa: E402

M = 5
#   Stop rather than fill the computer's memory
MIN_FREE_MB = 700


class PeakMemory:
    """The most memory (MB) used by this process and its children, or only its children."""

    def __init__(self, children_only: bool):
        self.children_only = children_only
        self.peak = 0.0
        self.processes = 0
        self._done = threading.Event()

    def __enter__(self):
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._done.set()
        self._thread.join()

    def _watch(self):
        me = psutil.Process()
        while not self._done.wait(0.5):
            children = me.children(recursive=True)
            total = 0
            for p in children + ([] if self.children_only else [me]):
                try:
                    total += p.memory_full_info().pss
                except psutil.Error:
                    pass
            if total / 1e6 > self.peak:
                self.peak, self.processes = total / 1e6, len(children)
            free = psutil.virtual_memory().available / 1e6
            if free < MIN_FREE_MB:
                print(f"STOPPED: {free:,.0f} MB free, using {total / 1e6:,.0f} MB", flush=True)
                for p in children:
                    try:
                        p.kill()
                    except psutil.Error:
                        pass
                os._exit(1)


def seconds(method: str, df: pl.DataFrame, seed: int) -> float:
    if method.startswith("mice"):
        model = design.MODELS_EXTERNAL[method]
        model(df, M, design.N_ITERATIONS, seed)
        return model.seconds
    df, variables = {**design.MODELS, **design.MODELS_EXTRA}[method](df)
    with tempfile.TemporaryDirectory() as path:
        started = time.perf_counter()
        SRMI(
            df=df, variables=variables, n_implicates=M, n_iterations=design.N_ITERATIONS, seed=seed,
            bootstrap=SRMI.Bootstrap(enabled=True), path_model=f"{path}/run",
        ).run()  # fmt: skip
        return time.perf_counter() - started


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, nargs="+", default=[5_000])
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--methods", nargs="+", default=["pmm", "mice_expert"])
    parser.add_argument("--year", type=lambda y: y if "-" in y else int(y), default=2025)
    args = parser.parse_args()
    logging.getLogger("survey_kit").setLevel(logging.WARNING)

    population = design.population(load_population(args.year))
    for n in args.n:
        for rep in range(args.reps):
            sample = population.sample(n, seed=rep, with_replacement=n > population.height)
            mechanism = design.MECHANISMS["mar_empirical"](0.3, population)
            missing, _ = design.apply_missingness(mechanism, sample, seed=rep)
            for method in args.methods:
                with PeakMemory(children_only=method.startswith("mice")) as memory:
                    took = seconds(method, missing, rep + 1)
                print(
                    f"n={n} rep={rep} {method}: {took:.1f}s, peak {memory.peak:,.0f} MB "
                    f"({memory.processes} child processes)",
                    flush=True,
                )
