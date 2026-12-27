"""
A run that doesn't work is an error, not a result.

    - a model that fails: run() raises, in parallel (the default) or not, and
      says which implicate, variable and error
    - a job killed for using too much memory: the same
    - a new SRMI in a folder that has a saved run: an error unless
      force_start=True (it used to return the saved run's values)
    - SRMI.load() still reads, resumes and extends a saved run
    - implicates can be added to a finished run
"""

import tempfile

import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.tutorials.data import synthetic_survey

c = pl.col


def error_of(function) -> str:
    try:
        function()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    raise AssertionError("no error")


if __name__ == "__main__":
    df = (
        synthetic_survey(n_households=600, n_replicates=1)
        .to_df(compress=False)
        .select(pl.int_range(pl.len()).alias("id"), age="a_age", sex="a_sex", insured="hi_yn", hours="hrswk")
    )
    folder = tempfile.mkdtemp()

    #   A regression can't use a missing predictor
    gaps = df.with_columns(age=pl.when(c("id") % 7 == 0).then(None).otherwise("age"))
    srmi = SRMI(gaps, index="id", predictors=["age", "sex"], n_implicates=2, n_iterations=2)
    srmi.add("hours", modeltype=Variable.ModelType.Regression, parameters=Parameters.Regression())
    error = error_of(srmi.run)
    assert "hours: ['age'] is missing" in error, error

    #   With steps that could fill it in, that's only known during the run
    steps = Variable.Transforms(pre=(c("sex") * 1).alias("sex"))
    for parallel in [True, False]:
        srmi = SRMI(gaps, index="id", predictors=["age", "sex"], n_implicates=2, n_iterations=2, parallel=parallel)
        srmi.add("insured")
        srmi.add("hours", modeltype=Variable.ModelType.Regression, parameters=Parameters.Regression(), transforms=steps)
        error = error_of(srmi.run)
        print(error)
        assert "['age'] is missing" in error, error
        if parallel:
            for text in ["2 of 2 implicates", "Implicate 1 (iteration 1, hours)", "Implicate 2 (iteration 1, hours)"]:
                assert text in error, error

    #   Killed: over its memory
    srmi = SRMI(
        df, index="id", predictors=["age", "sex"], n_implicates=1, n_iterations=2,
        parallel=CallInputs.budget(max_mem_in_mb=20, mem_per_job_mb=20),
    )  # fmt: skip
    srmi.add("hours")
    error = error_of(srmi.run)
    print(error)
    assert "KILLED" in error and "Implicate 1" in error, error

    #   A folder with a saved run
    path = f"{folder}/run"

    def new(predictors: list[str], force_start: bool = False, parallel: bool = False) -> SRMI:
        return SRMI(
            df, index="id", predictors=predictors, n_implicates=2, n_iterations=2, seed=3, parallel=parallel,
            storage=SRMI.Storage(path_model=path, force_start=force_start),
        ).add("hours")  # fmt: skip

    def values(srmi: SRMI) -> list:
        return srmi.df_implicates[0].lazy().collect()["hours"].to_list()

    first = new(["age"])
    first.run()
    kept = values(first)
    assert "already has a saved run" in error_of(lambda: new(["age", "sex"]))
    assert "already has a saved run" in error_of(
        lambda: SRMI(df, index="id", predictors=["age"], path_model=path)
    )

    loaded = SRMI.load(path)
    assert values(loaded) == kept
    loaded.run()
    assert values(loaded) == kept, "running a finished run again changed it"
    loaded.extend(3)
    assert loaded.replication.n_iterations == 3 and loaded.complete
    #   (the same object can run again)
    first.run()

    second = new(["age", "sex"], force_start=True, parallel=True)
    second.run()
    assert values(second) != kept
    assert values(SRMI.load(path)) == values(second)

    #   Interrupted after its first iteration, then resumed: each implicate's
    #       seed is saved with it, so it's the same as if it hadn't been
    whole = [f.lazy().collect()["hours"].to_list() for f in second.df_implicates]
    part = SRMI(
        df, index="id", predictors=["age", "sex"], n_implicates=2, n_iterations=2, seed=3, parallel=False,
        path_model=f"{folder}/interrupted",
    ).add("hours")  # fmt: skip
    run_iterations = SRMI._run_iterations
    SRMI._run_iterations = lambda self, first_iteration=1: self.implicates[0].run(iteration_number=1)
    part.run()
    SRMI._run_iterations = run_iterations
    resumed = SRMI.load(f"{folder}/interrupted")
    assert not resumed.complete
    resumed.run()
    assert resumed.complete
    assert [f.lazy().collect()["hours"].to_list() for f in resumed.df_implicates] == whole

    #   More implicates, added to a finished run: the first ones don't change,
    #       and the new ones aren't copies of them
    for parallel in [True, False]:
        for loaded in [True, False]:
            path = f"{folder}/more_{parallel}_{loaded}"
            srmi = SRMI(
                df, index="id", predictors=["age", "sex"], n_implicates=2, n_iterations=2, seed=3, parallel=parallel,
                path_model=path,
            ).add("hours")  # fmt: skip
            srmi.run()
            before = [f.lazy().collect()["hours"].to_list() for f in srmi.df_implicates]
            if loaded:
                srmi = SRMI.load(path)
            srmi.replication.n_implicates = 4
            srmi.run()
            after = [f.lazy().collect()["hours"].to_list() for f in srmi.df_implicates]
            assert len(after) == 4 and after[:2] == before
            assert not any(None in values for values in after)
            assert len({tuple(values) for values in after}) == 4, "a new implicate is a copy of another"
            assert len(SRMI.load(path).df_implicates) == 4, "saved with the run"
            #   (the same as asking for 4 to begin with)
            srmi = SRMI(
                df, index="id", predictors=["age", "sex"], n_implicates=4, n_iterations=2, seed=3, parallel=parallel,
            ).add("hours")  # fmt: skip
            srmi.run()
            assert [f.lazy().collect()["hours"].to_list() for f in srmi.df_implicates] == after

    print("PASSED")
