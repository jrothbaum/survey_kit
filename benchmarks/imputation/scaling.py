"""
How the time to impute grows with the number of predictors, and with the
number of levels in a categorical predictor: survey_kit, and mice split
across 5 processes (one for each completed file). The added predictors are
random, so this is about time only.

    uv run python benchmarks/imputation/scaling.py --predictors 10 100 --levels 10 200 \\
        --methods default rf

mice's --methods are its own: default (a logit and predictive mean matching),
cart, rf (needs ranger). Its time includes starting R and reading the data.
"""

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

M = 5
N_ITERATIONS = 3
IMPUTED = ["worked", "hours", "earnings", "insured"]
c = pl.col


def survey_kit(df: pl.DataFrame) -> float:
    started = time.perf_counter()
    predictors = [name for name in df.columns if name not in ["id", *IMPUTED]]
    srmi = SRMI(df, index="id", predictors=predictors, n_implicates=M, n_iterations=N_ITERATIONS, seed=1)
    srmi.add("worked").add("hours", universe="worked").add("earnings", universe="worked").add("insured")
    srmi.run()
    return time.perf_counter() - started


def mice(df: pl.DataFrame, method: str) -> float:
    script = str(Path(__file__).with_name("scaling.R"))
    with tempfile.TemporaryDirectory() as path:
        csv = f"{path}/data.csv"
        df.with_columns(c(pl.Boolean).cast(pl.Int8)).write_csv(csv, null_value="NA")
        started = time.perf_counter()
        runs = [subprocess.Popen(["Rscript", script, csv, method, str(seed + 1)]) for seed in range(M)]
        failed = [run.wait() for run in runs]
        if any(failed):
            raise RuntimeError(f"mice ({method}) failed")
        return time.perf_counter() - started


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=20_000)
    parser.add_argument("--predictors", type=int, nargs="*", default=[10, 50, 100])
    parser.add_argument("--levels", type=int, nargs="*", default=[10, 50, 100, 200])
    parser.add_argument("--methods", nargs="*", default=["default"])
    args = parser.parse_args()

    set_seed(1)
    rng = RandomNumberGenerator()
    survey = (
        synthetic_survey(n_households=args.n)
        .to_df(compress=False)
        .head(args.n)
        .select(
            id=pl.int_range(pl.len()), age="a_age", sex="a_sex", education="a_hga", region="gereg",
            insured="hi_yn", worked="ern_yn", hours="hrswk", earnings="ern_val",
        )
    )  # fmt: skip
    n = survey.height
    data = {
        f"{p} more numeric predictors": survey.with_columns(
            pl.Series(f"x{i}", rng.normal(size=n)) for i in range(p)
        )
        for p in args.predictors
    } | {
        f"a category with {levels} levels": survey.with_columns(
            occ=pl.Series([f"o{v}" for v in rng.integers(0, levels, n)])
        )
        for levels in args.levels
    }
    for name, df in data.items():
        print(f"{name}: survey_kit {survey_kit(df):.1f}s", flush=True)
        for method in args.methods:
            print(f"{name}: mice {method} {mice(df, method):.1f}s", flush=True)
