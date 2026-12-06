"""
Time survey_kit's statistics and calibration on a fixed set of scenarios.

Runs against whichever survey_kit is importable (compare.py points it at
a git ref through PYTHONPATH) and writes the timings as JSON:

    uv run python benchmarks/run.py --out results.json
    uv run python benchmarks/run.py --only calibration --repeats 5

Each scenario runs once to warm up, then --repeats times; the median and
the minimum are reported. Inputs come in two forms:
    eager - an in-memory polars DataFrame
    lazy  - pl.scan_parquet() of the same data, with a join on top, the
            usual shape of real input (read from disk, linked to another
            file). This is the form that exposes plans being re-run.

Scenarios should only use API that older versions also have, so any two
versions can be compared. Add a scenario by appending to SCENARIOS.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import statistics as pystats
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import polars as pl

import survey_kit
from survey_kit import logger
from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.moment import Moment
from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.formula_builder import FormulaBuilder
from survey_kit.utilities.random import RandomData, generate_seed, set_seed

SIZES = {
    #   rows, replicate weights, calibration by-groups (sequential, combined)
    "small": dict(n_rows=50_000, n_replicates=20, groups_seq=10, groups_comb=5),
    "default": dict(n_rows=200_000, n_replicates=40, groups_seq=20, groups_comb=10),
}


def make_data(dir_data: Path, n_rows: int, n_replicates: int, seed: int = 20261206):
    """
    Write the benchmark data to parquet: main.parquet (variables and
    weights) and extra.parquet (one more column, joined on in the lazy
    form).
    """
    set_seed(seed)
    df = pl.concat(
        [
            RandomData(n_rows=n_rows, seed=generate_seed())
            .index("index")
            .integer("year", 2016, 2023)
            .integer("g", 1, 20)
            .integer("v_1", 1, 10)
            .float("v_2", 0, 1)
            .integer("income", 0, 200_000)
            .float("unused_1", 0, 1)
            .float("unused_2", 0, 1)
            .np_distribution("weight_base", "normal", loc=10, scale=1)
            .to_df(),
            bayes_bootstrap(
                n_rows=n_rows,
                n_draws=n_replicates + 1,
                seed=generate_seed(),
                initial_weight_index=0,
                prefix="weight_",
            ),
        ],
        how="horizontal",
    )
    df.drop("v_2").write_parquet(dir_data / "main.parquet")
    df.select("index", "v_2").write_parquet(dir_data / "extra.parquet")


def load(dir_data: Path, form: str):
    lazy = pl.scan_parquet(dir_data / "main.parquet").join(
        pl.scan_parquet(dir_data / "extra.parquet"), on="index"
    )
    return lazy if form == "lazy" else lazy.collect()


#   ---- scenarios: each takes (dir_data, form, size) and does the work ----


def stats_batched(dir_data, form, size):
    #   One Statistics, one by-grouping: the batched replicate path
    StatCalculator(
        load(dir_data, form),
        statistics=Statistics(stats=["mean", "median"], columns=["v_1", "v_2", "income"]),
        weight="weight_0",
        replicates=Replicates(
            weight_stub="weight_", n_replicates=size["n_replicates"], bootstrap=True
        ),
        by=dict(year=["year"]),
        display=False,
    )


def stats_per_replicate(dir_data, form, size):
    #   Two by-groupings: the general path, one pass per replicate weight
    StatCalculator(
        load(dir_data, form),
        statistics=Statistics(stats=["mean", "median"], columns=["v_1", "v_2", "income"]),
        weight="weight_0",
        replicates=Replicates(
            weight_stub="weight_", n_replicates=size["n_replicates"], bootstrap=True
        ),
        by=dict(year=["year"], all=[]),
        display=False,
    )


def _calibrate(dir_data, form, n_groups: int, aggregation: str):
    df = load(dir_data, "lazy").filter(pl.col("g") <= n_groups)
    if form == "eager":
        df = df.collect()
    f = FormulaBuilder(df=df, constant=False)
    f.continuous(columns=["v_1", "v_2"])
    m = Moment(df=df, formula=f.formula, weight="weight_base", index="index", by=["g"], rescale=True)
    c = Calibration(df=df, moments=m, weight="weight_0", aggregation=aggregation)
    c.run(min_obs=0, bounds=(0.000001, 1000), print_diagnostics=False)


def calibration_sequential(dir_data, form, size):
    _calibrate(dir_data, form, size["groups_seq"], "Sequential")


def calibration_combined(dir_data, form, size):
    _calibrate(dir_data, form, size["groups_comb"], "Combined")


SCENARIOS = {
    "statistics": [
        ("stats_batched", stats_batched),
        ("stats_per_replicate", stats_per_replicate),
    ],
    "calibration": [
        ("calibration_sequential", calibration_sequential),
        ("calibration_combined", calibration_combined),
    ],
}
FORMS = ["eager", "lazy"]


def _git_sha(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--size", choices=list(SIZES), default="default")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", choices=list(SCENARIOS), action="append",
                        help="Only these groups (repeatable). Default: all.")
    parser.add_argument("--scenario", action="append",
                        help="Only scenarios whose name contains this (repeatable).")
    parser.add_argument("--out", help="Write results as JSON here.")
    args = parser.parse_args()

    #   Keep survey_kit's own logging from swamping the timings' output
    logger.setLevel("WARNING")

    size = SIZES[args.size]
    src = Path(survey_kit.__file__).resolve().parent
    print(f"survey_kit from {src} ({_git_sha(src)}), size={args.size}", file=sys.stderr)

    results = []
    with tempfile.TemporaryDirectory(prefix="survey_kit_bench_") as tmp:
        dir_data = Path(tmp)
        make_data(dir_data, size["n_rows"], size["n_replicates"])
        for group in args.only or list(SCENARIOS):
            for name, fn in SCENARIOS[group]:
                if args.scenario and not any(s in name for s in args.scenario):
                    continue
                for form in FORMS:
                    fn(dir_data, form, size)  # warm-up
                    times = []
                    for _ in range(args.repeats):
                        t = time.perf_counter()
                        fn(dir_data, form, size)
                        times.append(time.perf_counter() - t)
                    row = dict(
                        group=group, scenario=name, input=form,
                        median_s=pystats.median(times), min_s=min(times), times_s=times,
                    )
                    results.append(row)
                    print(f"{name:26s} {form:5s} median {row['median_s']:7.3f}s  "
                          f"min {row['min_s']:7.3f}s", file=sys.stderr)

    out = dict(
        survey_kit_path=str(src),
        git_sha=_git_sha(src),
        size=args.size,
        size_params=size,
        repeats=args.repeats,
        versions={
            name: importlib.metadata.version(name)
            for name in ("polars", "narwhals", "numpy", "scipy")
        },
        python=sys.version.split()[0],
        cpus=os.cpu_count(),
        results=results,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
    else:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
