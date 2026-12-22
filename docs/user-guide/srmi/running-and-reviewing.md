# Running: Weights, Parallel, Saving

## Survey weights

```python
srmi = SRMI(..., defaults=SRMI.Defaults(weight="weight"))
```

The models and each variable's summary statistics are then weighted.

## Implicates and iterations

```python
replication=SRMI.Replication(n_implicates=5, n_iterations=10, seed=1234)
```

Each implicate is an independent chain: its own bootstrap of the data (on by default,
`SRMI.Bootstrap`), its own draws. `n_iterations="auto"` or `SRMI.Convergence(...)` runs until
the chains have mixed - see [Convergence](diagnostics-convergence.md).

## Parallel

Implicates run in parallel by default, sharing the machine's CPUs. To cap what a run may use:

```python
from survey_kit.orchestration.utilities import CallInputs

srmi = SRMI(
    ...,
    parallel=CallInputs.budget(max_cpus=8, max_mem_in_mb=12_000, mem_per_job_mb=3_000),
)
```

`budget` runs as many implicates at once as the CPUs and memory allow, splits the CPUs among
them, and stops a job that goes over `mem_per_job_mb`. `parallel=False` runs them one after
another. The same `parallel=` argument works for the standard-error functions (see the
[Statistics guide](../statistics.md)).

## Saving, resuming and extending

```python
storage=SRMI.Storage(path_model="/data/imputation/my_run")
```

Progress is saved after each iteration. After an interruption, load the run and call `run()`
again to pick up where it stopped:

```python
srmi = SRMI.load("/data/imputation/my_run")
srmi.run()
```

To add iterations to a finished run (after the diagnostics show it hasn't settled), call
`srmi.extend(n_iterations)` - in memory or after `SRMI.load()`. Each implicate continues from
its own state. `force_start=True` in `Storage` deletes anything saved and starts over.

`srmi.df_implicates` gives the completed data, one frame per implicate, read from the saved
run (polars results are lazy frames - `.collect()` them).

## Warnings

```python
srmi.warnings()
```

Anything that needs your attention - a model that couldn't be fit the usual way, chains that
didn't converge - in one table, with the implicate, iteration and variable it came from. They
are also repeated at the end of the log and saved with the run.
