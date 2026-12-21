"""
SRMI.extend() with the implicates run as parallel jobs, each loading its
implicate from disk: a finished run of 3 iterations, loaded and extended
to 5, matches a straight run of 5. A two-part variable, so the finalize
hooks drop a scratch y/n the extension still needs.
"""

from survey_kit.orchestration.utilities import CallInputs


def main():
    import narwhals as nw
    import polars as pl

    from survey_kit import config, logger
    from survey_kit.imputation.parameters import Parameters
    from survey_kit.imputation.srmi import SRMI
    from survey_kit.imputation.variable import Variable
    from survey_kit.utilities.random import RandomNumberGenerator, set_seed

    path = f"{config.path_temp_files}/py_srmi_extend_parallel"
    rng = RandomNumberGenerator()
    x = rng.normal(size=1000)
    amount = pl.Series(rng.normal(size=1000) + x)
    df = pl.DataFrame({"id": range(1000), "x": x}).with_columns(
        amount=pl.when(pl.Series(rng.random(1000) < 0.3))
        .then(None)
        .when(amount < 0)
        .then(0.0)
        .otherwise(amount.exp())
    )

    def run(n_iterations, name):
        data, variables = Variable.two_part(
            df=df, impute_var="amount", model=["x"], parameters=Parameters.Regression()
        )
        srmi = SRMI(
            df=data,
            variables=variables,
            index=["id"],
            replication=SRMI.Replication(n_implicates=2, n_iterations=n_iterations, seed=11),
            parallel=CallInputs.budget(max_cpus=2, max_mem_in_mb=2000, mem_per_job_mb=1000),
            bootstrap=SRMI.Bootstrap(enabled=True),
            storage=SRMI.Storage(path_model=f"{path}_{name}", force_start=True),
        )
        srmi.run()
        return srmi

    def imputed(srmi):
        return [nw.from_native(d).lazy().collect().to_native() for d in srmi.df_implicates]

    set_seed(12)
    straight = imputed(run(5, "straight"))
    set_seed(12)
    run(3, "extended")
    srmi = SRMI.load(f"{path}_extended")
    srmi.extend(5)
    extended = imputed(srmi)

    assert srmi.complete and srmi.replication.n_iterations == 5
    for a, b in zip(straight, extended):
        assert a.columns == b.columns, (a.columns, b.columns)
        assert b["amount"].null_count() == 0
        assert a.select("id", "amount").equals(b.select("id", "amount")), "extended != straight"
    logger.info("srmi_extend_parallel: all checks passed")


if __name__ == "__main__":
    main()
