"""
How SRMI runs its implicates and what it prints: the same values whatever the
number of iterations in each job, resumed or not, and with verbose=False only
progress and warnings on the console (the rest is in the logs folder).
"""

import contextlib
import io
from pathlib import Path


def fail_at_second_iteration(df):
    if df["y"].null_count() == 0:
        raise ValueError("my step broke")
    return df


def main():
    import polars as pl

    from survey_kit import config, logger
    from survey_kit.imputation.srmi import SRMI
    from survey_kit.imputation.variable import Variable
    from survey_kit.orchestration.utilities import CallInputs
    from survey_kit.utilities.logging import SurveyKitLoggingStreamHandler
    from survey_kit.utilities.random import RandomData

    path = f"{config.path_temp_files}/py_srmi_jobs"
    c = pl.col
    df = (
        RandomData(n_rows=800, seed=20261227)
        .index("id")
        .np_distribution("x", "normal")
        .np_distribution("e", "normal")
        .float("u", 0, 1)
        .to_df(compress=False)
        .with_columns(y=c("x") + c("e"), z=c("x") - c("e") > 0)
        .with_columns(
            y=pl.when(c("u") < 0.3).then(None).otherwise(c("y")),
            z=pl.when(c("u") > 0.8).then(None).otherwise(c("z")),
        )
        .select("id", "x", "y", "z")
    )

    def build(name, parallel, verbose=False, n_iterations=3, **settings):
        srmi = SRMI(
            df, index="id", predictors=["x"], n_implicates=2, n_iterations=n_iterations, seed=5,
            parallel=parallel, verbose=verbose,
            storage=SRMI.Storage(path_model=f"{path}_{name}", force_start=True),
        )
        srmi.add("y", **settings)
        srmi.add("z")
        return srmi

    @contextlib.contextmanager
    def console():
        """What the survey_kit console handler writes."""
        handlers = [h for h in logger.handlers if isinstance(h, SurveyKitLoggingStreamHandler)]
        assert len(handlers) == 1
        text = io.StringIO()
        stream = handlers[0].setStream(text)
        try:
            yield text
        finally:
            handlers[0].setStream(stream)

    def values(srmi):
        return pl.concat([d.lazy().collect() for d in srmi.df_implicates])

    #   1) One job for each implicate, one for each iteration, chunks of
    #       variables, or no jobs at all: the same values
    with console() as quiet:
        srmi = build("one_job", True)
        srmi.run()
    expected = values(srmi)
    assert expected.null_count().sum_horizontal().item() == 0
    for name, parallel in dict(
        iteration_1=SRMI.Parallel(iterations_per_job=1),
        iteration_2=SRMI.Parallel(iterations_per_job=2),
        variables_1=SRMI.Parallel(variables_per_job=1),
        not_parallel=False,
    ).items():
        srmi = build(name, parallel)
        srmi.run()
        assert values(srmi).equals(expected), name

    #   2) Stopped after 2 iterations and continued
    build("extended", True, n_iterations=2).run()
    srmi = SRMI.load(f"{path}_extended")
    srmi.extend(3)
    assert values(srmi).equals(expected)

    #   3) Quiet: progress, the end of the run and where the logs are
    text = quiet.getvalue()
    assert "6 of 6 iterations done" in text and "Finished in" in text and "_one_job.srmi/logs" in text
    assert "Running lightgbm" not in text and "BEGIN CODE" not in text
    assert len(text.splitlines()) < 20, text
    logs = Path(f"{path}_one_job.srmi/logs")
    assert "Running lightgbm" in (logs / "run.log").read_text(encoding="utf-8")
    assert "Imputation statistics after iteration #3" in (logs / "1" / "000.parent.log").read_text(encoding="utf-8")

    with console() as loud:
        srmi = build("verbose", True, verbose=True)
        srmi.run()
    assert values(srmi).equals(expected)
    assert "Running lightgbm" in loud.getvalue()

    #   4) A failed job says where, and its traceback is in run.log
    srmi = build("fails", True, transforms=Variable.Transforms(pre=[Variable.PrePost.Function(fail_at_second_iteration)]))
    try:
        srmi.run()
    except RuntimeError as error:
        assert "Implicate 1 (iteration 2, y): ValueError: my step broke" in str(error), error
    else:
        raise AssertionError("should have failed")
    assert "Traceback" in Path(f"{path}_fails.srmi/logs/run.log").read_text(encoding="utf-8")

    #   5) CPUs: 1 for each job in a small file, unless they're set or a model is slow to fit
    assert build("cpus", True)._job_call_inputs().n_cpu == 1
    assert build("cpus", CallInputs(n_cpu=2))._job_call_inputs().n_cpu == 2
    forest = build("cpus", True)
    forest.variables[0].modeltype = Variable.ModelType.RandomForest
    assert forest._job_call_inputs().n_cpu == 0

    logger.info("srmi_jobs_and_output tests passed")


if __name__ == "__main__":
    main()
