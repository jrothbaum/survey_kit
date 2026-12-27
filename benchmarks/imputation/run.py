"""
Monte Carlo evaluation of imputation models on CPS ASEC earnings.

--design picks what's missing and how it's scored:
    earnings  earnings alone (scenarios.py)
    work      earnings, weeks and hours together, chained, with richer
              predictors (scenarios_work.py)
    categories  education and occupation (about 525 codes) as well as
              earnings, weeks and hours (scenarios_categories.py)

Each replication:
    1. draws a sample from the population (population.py: ASEC adults
       with reported earnings): --sampling srs, a simple random sample of
       --n; or pps, a Poisson sample with expected size --n and
       selection probability proportional to 1 / the CPS supplement
       weight (the real design's unequal probabilities), weighted by
       1 / probability - imputation and analysis are then weighted, and
       the truth stays the unweighted population value
    2. draws Bayesian bootstrap weights for it (within-imputation SEs)
    3. scores the complete sample - the CONTROL: if it misses nominal
       coverage, the variance estimator is at fault, not the imputation
    4. for each mechanism: sets the design's targets missing, scores the
       complete cases (the naive baseline), then imputes with each model
       and scores the Rubin's-rules estimates

Every model in a replication x mechanism sees the same sample and the
same missing rows (common random numbers), so model differences aren't
sampling noise between models. Seeds derive from (--seed, rep,
mechanism, model), so any cell can be rerun alone and reproduce.

Resumable: one parquet per cell under <out>/results/, skipped if it
exists. A cell that raises writes <cell>.error.txt instead, and the run
continues - rerun after a fix and only the missing cells run.

    uv run python benchmarks/imputation/run.py --label pilot --reps 0-9 --workers 4
    uv run python benchmarks/imputation/run.py --label pilot --reps 10-19 \\
        --mechanisms mcar mar_complex --models pmm lightgbm
    uv run python benchmarks/imputation/run.py --label work --design work --workers 4

Then score with report.py --label <label>. Run under a memory cap (see
tests/main conventions), and not alongside other LightGBM-heavy jobs.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import shutil
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from population import DIR_OUTPUT, load_population  # noqa: E402

from survey_kit.imputation.srmi import SRMI  # noqa: E402
from survey_kit.orchestration.callers import run_function_list  # noqa: E402
from survey_kit.orchestration.from_python import FunctionFromPython  # noqa: E402
from survey_kit.orchestration.utilities import CallInputs, CallTypes  # noqa: E402
from survey_kit.statistics.bootstrap import bayes_bootstrap  # noqa: E402
from survey_kit.statistics.replicates import Replicates  # noqa: E402
from survey_kit.utilities.random import RandomNumberGenerator, set_seed  # noqa: E402

#   Config keys that must match to add replications to an existing label,
#       with the value a label recorded before the key existed
_STUDY_KEYS = ["year", "n", "rate", "implicates", "n_boot", "seed", "design", "sampling"]
_STUDY_KEY_DEFAULTS = {"design": "earnings", "sampling": "srs"}

#   --design -> module
DESIGNS = {
    "earnings": "scenarios",
    "work": "scenarios_work",
    "complex": "scenarios_complex",
    "complex_real": "scenarios_complex_real",
    "categories": "scenarios_categories",
}

#   SRMI's survey weight column when --sampling pps
DESIGN_WEIGHT = "design_weight"


def load_design(name: str):
    return importlib.import_module(DESIGNS[name])


def design_models(design) -> dict:
    """The design's models: its defaults plus any extras (MODELS_EXTRA)."""
    return {**design.MODELS, **getattr(design, "MODELS_EXTRA", {}), **external_models(design)}


def external_models(design) -> dict:
    """Models that aren't SRMI's: (df, m, maxit, seed) -> the completed datasets."""
    return getattr(design, "MODELS_EXTERNAL", {})


def cell_seed(*parts) -> int:
    """Deterministic seed for one cell - independent of run order."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) % (2**31 - 2) + 1


def parse_reps(spec: str) -> list[int]:
    reps = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            reps.extend(range(int(lo), int(hi) + 1))
        else:
            reps.append(int(part))
    return reps


#   Set in orchestrator tasks: their stdout is only collected when they
#       finish, so progress also goes here (<study>/tasks.log)
LOG_FILE: Path | None = None
LOG_PREFIX = ""


def log(message: str):
    line = f"{time.strftime('%H:%M:%S')} {LOG_PREFIX}{message}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")


def write_cell(path: Path, df: pl.DataFrame, **columns):
    #   Same value columns in every cell: StatCalculator.to_long() has no
    #       df/fmi, MultipleImputation.to_long() does
    missing = [c for c in ["se", "df", "fmi"] if c not in df.columns]
    df.with_columns(
        [pl.lit(None, dtype=pl.Float64).alias(c) for c in missing]
        + [pl.lit(v).alias(k) for k, v in columns.items()]
    ).write_parquet(path)


def run_cell(path: Path, label: str, fn, **columns):
    """Run fn() -> long results unless path exists; record failures."""
    if path.exists():
        return
    path_error = path.with_suffix(".error.txt")
    t0 = time.perf_counter()
    try:
        df = fn()
    except Exception:
        path_error.write_text(traceback.format_exc())
        log(f"  FAILED {label} - see {path_error.name}")
        return
    seconds = time.perf_counter() - t0
    write_cell(path, df, seconds=seconds, **columns)
    path_error.unlink(missing_ok=True)
    log(f"  {label}: {seconds:.1f}s")


def selection_probabilities(weight: np.ndarray, n: int) -> np.ndarray:
    """
    min(1, c / weight), with c solved so the probabilities sum to n -
    selection proportional to 1 / weight, capped at certainty.
    """
    inverse = 1.0 / weight
    c = brentq(lambda c: np.minimum(1.0, c * inverse).sum() - n, 0.0, n / inverse.min())
    return np.minimum(1.0, c * inverse)


def draw_sample(args, rep: int, df_pop: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    """(sample, base weights) for one replication."""
    set_seed(cell_seed(args.seed, rep, "sample"))
    if args.sampling == "srs":
        rows = RandomNumberGenerator().choice(df_pop.height, size=args.n, replace=False)
        return df_pop[sorted(rows)], np.ones(args.n)
    pi = selection_probabilities(df_pop["weight"].to_numpy(), args.n)
    selected = RandomNumberGenerator().uniform(size=df_pop.height) < pi
    return df_pop.filter(pl.Series(selected)), 1.0 / pi[selected]


def run_reps(
    args,
    reps: list[int],
    df_pop: pl.DataFrame,
    dir_results: Path,
    dir_srmi: Path,
    mechanisms: list[str] | None = None,
    complete_data: bool = True,
):
    """
    Run cells of the given replications in this process: the complete-data
    control (if complete_data) and every model under each of mechanisms
    (default args.mechanisms).
    """
    if mechanisms is None:
        mechanisms = args.mechanisms
    design = load_design(args.design)
    weighted = args.sampling != "srs"
    replicates = Replicates(weight_stub="w_", n_replicates=args.n_boot, bootstrap=True)

    for rep in reps:
        log(f"rep {rep}")
        df_sample, base_weight = draw_sample(args, rep, df_pop)
        if weighted:
            df_sample = df_sample.with_columns(pl.Series(DESIGN_WEIGHT, base_weight))

        #   Base weight w_0 (1 when unweighted), Bayesian bootstrap
        #       replicates w_r = base weight x bootstrap draw
        df_weights = bayes_bootstrap(
            n_rows=df_sample.height,
            n_draws=args.n_boot,
            seed=cell_seed(args.seed, rep, "bootstrap"),
            prefix="w_",
            initial_weight_index=1,
        )
        df_weights = df_weights.with_columns(
            pl.col(c) * pl.Series(base_weight) for c in df_weights.columns
        ).with_columns(pl.Series("w_0", base_weight), df_sample["id"])
        df_sample_w = df_sample.join(df_weights, on="id")

        if complete_data:
            run_cell(
                dir_results / f"rep{rep:04d}__none__complete_data.parquet",
                "complete_data",
                lambda: design.analyze_complete(df_sample_w, replicates, weighted=weighted),
                rep=rep,
                mechanism="none",
                method="complete_data",
                missing_rate=0.0,
            )

        for mechanism_name in mechanisms:
            mechanism = design.MECHANISMS[mechanism_name](args.rate, df_pop)
            df_missing, mask = design.apply_missingness(
                mechanism, df_sample, seed=cell_seed(args.seed, rep, mechanism_name)
            )
            missing_rate = float(mask.mean())

            run_cell(
                dir_results / f"rep{rep:04d}__{mechanism_name}__complete_case.parquet",
                f"{mechanism_name} / complete_case",
                lambda: design.analyze_complete(
                    df_sample_w.filter(pl.Series(~mask)), replicates, weighted=weighted
                ),
                rep=rep,
                mechanism=mechanism_name,
                method="complete_case",
                missing_rate=missing_rate,
            )

            for model_name in args.models:

                cell = f"rep{rep:04d}__{mechanism_name}__{model_name}"

                def impute_and_analyze():
                    seed = cell_seed(args.seed, rep, mechanism_name, model_name)
                    set_seed(seed)
                    if model_name in external_models(design):
                        if weighted:
                            raise ValueError(f"{model_name} doesn't use weights: --sampling srs only")
                        implicates = external_models(design)[model_name](
                            df_missing, args.implicates, design.N_ITERATIONS, seed
                        )
                        return design.analyze_implicates(implicates, df_weights, replicates)
                    #   variables, or a function that adds them to the SRMI, with settings for it
                    df_in, variables, *settings = design_models(design)[model_name](df_missing)
                    srmi = SRMI(
                        df=df_in,
                        variables=None if callable(variables) else variables,
                        **(settings[0] if settings else {}),
                        weight=DESIGN_WEIGHT if weighted else "",
                        replication=SRMI.Replication(
                            n_implicates=args.implicates, n_iterations=design.N_ITERATIONS
                        ),
                        parallel=SRMI.Parallel(enabled=False),
                        bootstrap=SRMI.Bootstrap(enabled=True),
                        storage=SRMI.Storage(
                            path_model=str(dir_srmi / cell), force_start=True
                        ),
                    )
                    if callable(variables):
                        variables(srmi)
                    srmi.run()
                    try:
                        return design.analyze_implicates(
                            list(srmi.df_implicates), df_weights, replicates, weighted=weighted
                        )
                    finally:
                        #   Per-cell scratch (no collisions between workers),
                        #       removed once the implicates are analyzed
                        for path in dir_srmi.glob(f"{cell}*"):
                            shutil.rmtree(path, ignore_errors=True)

                run_cell(
                    dir_results / f"{cell}.parquet",
                    f"{mechanism_name} / {model_name}",
                    impute_and_analyze,
                    rep=rep,
                    mechanism=mechanism_name,
                    method=model_name,
                    missing_rate=missing_rate,
                )


def run_task(args: dict, rep: int, mechanism: str):
    """
    One orchestrator task: replication rep's cells for one mechanism
    (every model), or its complete-data control when mechanism is "none".
    Runs in its own process, so it reloads the population (under a second).
    """
    global LOG_FILE, LOG_PREFIX
    args = argparse.Namespace(**args)
    LOG_FILE = DIR_OUTPUT / "runs" / args.label / "tasks.log"
    LOG_PREFIX = f"[rep {rep} {mechanism}] "
    if not args.verbose:
        logging.getLogger("survey_kit").setLevel(logging.WARNING)
    design = load_design(args.design)
    df_pop = design.population(load_population(args.year))
    dir_study = DIR_OUTPUT / "runs" / args.label
    run_reps(
        args,
        [rep],
        df_pop,
        dir_study / "results",
        dir_study / "srmi_scratch",
        mechanisms=[] if mechanism == "none" else [mechanism],
        complete_data=mechanism == "none",
    )


def task_cells(args, rep: int, mechanism: str) -> list[str]:
    """Result file names run_task(args, rep, mechanism) writes."""
    if mechanism == "none":
        return [f"rep{rep:04d}__none__complete_data.parquet"]
    return [
        f"rep{rep:04d}__{mechanism}__{method}.parquet"
        for method in ["complete_case", *args.models]
    ]


def run_workers(args, reps: list[int], dir_study: Path):
    """
    Run the missing cells through survey_kit's orchestrator: one shell
    task per replication x mechanism (plus one per replication for the
    complete-data control), at most args.workers at a time, each with
    cores/workers threads (the orchestrator sets Config().cpus at the top
    of each task's script, before polars/LightGBM start their pools).
    A finished task frees its slot for the next, so a slow model doesn't
    leave cores idle at the end. Progress lines go to <study>/tasks.log;
    task scripts and the orchestrator's log to <study>/orchestrator/.
    """
    threads = max(1, (os.cpu_count() or 1) // args.workers)
    #   Idle OpenMP threads sleep instead of spinning: several OpenMP
    #       runtimes get loaded (system, scikit-learn's, igraph's), each
    #       with its own pool, and spinning pools across workers
    #       oversubscribe the cores - LightGBM cells went from ~6s to
    #       minutes with 4 workers. Task processes inherit this environment.
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

    dir_results = dir_study / "results"
    args_task = {k: v for k, v in vars(args).items() if k not in ["reps", "workers"]}
    functions = []
    for rep in reps:
        for mechanism in ["none", *args.mechanisms]:
            if all((dir_results / f).exists() for f in task_cells(args, rep, mechanism)):
                continue
            functions.append(
                FunctionFromPython(
                    function=run_task,
                    load_from_file=str(Path(__file__).resolve()),
                    parameters={"args": args_task, "rep": rep, "mechanism": mechanism},
                )
            )
    log(f"{len(functions)} task(s) to run, {args.workers} at a time, {threads} threads each")
    if not functions:
        return

    path_temp = dir_study / "orchestrator"
    path_temp.mkdir(exist_ok=True)
    log_all = run_function_list(
        functions,
        path_temp=str(path_temp),
        call_input=CallInputs(
            call_type=CallTypes.shell, n_cpu=threads, process_limit=args.workers
        ),
        run_all=True,
    )
    with open(path_temp / "run.log", "a") as f:
        f.write(log_all or "")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--label", required=True, help="study name (output folder)")
    parser.add_argument("--reps", default="0-9", help="e.g. 0-9 or 0,3,5-7")
    parser.add_argument(
        "--year", type=lambda y: y if "-" in y else int(y), default=2025, help='e.g. 2025, or "2021-2025" together'
    )
    parser.add_argument("--n", type=int, default=5_000, help="sample size per replication")
    parser.add_argument("--rate", type=float, default=0.3, help="missing rate")
    parser.add_argument("--implicates", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=50, help="bootstrap replicate weights")
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--design", choices=list(DESIGNS), default="earnings")
    parser.add_argument("--sampling", choices=["srs", "pps"], default="srs")
    parser.add_argument("--mechanisms", nargs="+", help="default: all of the design's")
    parser.add_argument(
        "--models", nargs="+", help="default: the design's MODELS (MODELS_EXTRA only if named)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="tasks (replication x mechanism) run at once, each with cores/workers threads",
    )
    parser.add_argument("--verbose", action="store_true", help="keep survey_kit's INFO logging")
    args = parser.parse_args()

    design = load_design(args.design)
    args.mechanisms = args.mechanisms or list(design.MECHANISMS)
    args.models = args.models or list(design.MODELS)
    unknown = [m for m in args.mechanisms if m not in design.MECHANISMS] + [
        m for m in args.models if m not in design_models(design)
    ]
    if unknown:
        parser.error(f"unknown mechanism/model: {unknown}")

    if not args.verbose:
        logging.getLogger("survey_kit").setLevel(logging.WARNING)

    dir_study = DIR_OUTPUT / "runs" / args.label
    dir_results = dir_study / "results"
    dir_results.mkdir(parents=True, exist_ok=True)

    config = {k: getattr(args, k) for k in _STUDY_KEYS}
    path_config = dir_study / "config.json"
    if path_config.exists():
        existing = {**_STUDY_KEY_DEFAULTS, **json.loads(path_config.read_text())}
        if existing != config:
            parser.error(
                f"--label {args.label} was run with {existing}; these args give "
                f"{config}. Use a new label to change the study design."
            )
    else:
        path_config.write_text(json.dumps(config, indent=2))

    df_pop = design.population(load_population(args.year))
    log(f"population: {df_pop.height:,} rows")

    path_truth = dir_study / "truth.parquet"
    if not path_truth.exists():
        design.analyze_truth(df_pop).write_parquet(path_truth)
        log("wrote truth")

    reps = parse_reps(args.reps)
    if args.workers > 1:
        run_workers(args, reps, dir_study)
    else:
        run_reps(args, reps, df_pop, dir_results, dir_study / "srmi_scratch")

    errors = sorted(dir_results.glob("*.error.txt"))
    if errors:
        log(f"{len(errors)} cell(s) failed: {[p.name for p in errors]}")
    log("done")


if __name__ == "__main__":
    main()
