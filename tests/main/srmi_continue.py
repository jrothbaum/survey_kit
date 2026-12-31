"""
Continuing and combining SRMI runs, and columns saved alongside implicates.

    1. SRMI.load_to_continue_prior(): impute more variables on top of a
       finished run. Each new implicate starts from the matching prior
       implicate, so the new models see the prior's imputed values, and the
       prior run on disk isn't touched.
    2. load_to_continue_prior(path_append=..., append_condition=...,
       append_to_index=...): stack another finished run's rows (here a
       second year) onto the prior's before continuing.
    3. SRMI.load_with_continued(): read the prior run back with the
       continued run's variables merged in, implicate by implicate.
    4. Implicate.save_appended_cols_to_implicate() +
       SRMI.df_implicates_with_appended_cols / df_implicates_by_index(...,
       with_appended_cols=True): statistics computed from each implicate
       (e.g. a poverty measure) saved next to it and read back with it.
    5. load_to_continue_prior() brings those saved columns along.
    6. SRMI.pipe(): merge on a file with a new variable, seen for half the
       people, and impute it in another folder. append_to_original= saves it
       alongside the original run's implicates when the run finishes.
    7. Without a path_model_new, each continued run gets a new folder.
    8. An implicate's version of a column is used over the main data's, and
       add() prepares a new variable (universe=, a y/n and its amount).
    9. tune=True in a continued run uses the first implicate, where the
       prior run's variables are filled in.
"""

import json
import os
import shutil

import numpy as np
import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.tuning import HyperparameterSpace, IntRange, Tuner
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.utilities.dataframe import join_list
from survey_kit.utilities.random import RandomData
from survey_kit import logger, config

from _imputation_test_utils import capture_global_log

path_scratch = config.path_temp_files
N_IMPLICATES = 2


def make_data(n: int, year: int, seed: int) -> pl.DataFrame:
    """
    x drives y1, y1 drives y2 (and y2 barely depends on x once y1 is
    known), so a y2 model that sees the imputed y1 recovers y1's draws.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y1 = 0.5 * x + rng.normal(scale=1.0, size=n)
    y2 = 3.0 * y1 + rng.normal(scale=0.3, size=n)
    missing1 = rng.random(n) < 0.3
    missing2 = rng.random(n) < 0.3
    return pl.DataFrame(
        {
            "id": np.arange(n),
            "year": year,
            "x": x,
            "y1": np.where(missing1, np.nan, y1),
            "y2": np.where(missing2, np.nan, y2),
        }
    ).with_columns(pl.col("y1", "y2").fill_nan(None))


def pmm(var: str, model: list[str]) -> Variable:
    return Variable(
        impute_var=var,
        model=model,
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(),
    )


def run_first(df: pl.DataFrame, path: str) -> SRMI:
    srmi = SRMI(
        df=df,
        variables=[pmm("y1", ["x"])],
        index=["id"],
        replication=SRMI.Replication(n_implicates=N_IMPLICATES, n_iterations=1, seed=11),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(path_model=path, force_start=True),
    )
    srmi.run()
    return srmi


def implicate_values(srmi: SRMI, columns: list[str]) -> list[pl.DataFrame]:
    return [df.lazy().collect().select(columns).sort(columns[0]) for df in srmi.df_implicates]


#   ============================================================
#   1. load_to_continue_prior: impute y2 on top of the y1 run
#   ============================================================
df_2023 = make_data(n=2000, year=2023, seed=1)
path_prior = f"{path_scratch}/py_srmi_continue_prior"
path_next = f"{path_scratch}/py_srmi_continue_next"

prior = run_first(df_2023, path_prior)
prior_y1 = implicate_values(prior, ["id", "y1"])
assert all(d["y1"].null_count() == 0 for d in prior_y1)
#   Different implicates drew different values
assert not prior_y1[0].equals(prior_y1[1])

#   path_model_new must differ from the prior's path, with or without
#   the ".srmi" SRMI.Storage adds
for path_a, path_b in [
    (path_prior, path_prior),
    (path_prior, f"{path_prior}.srmi"),
    (f"{path_prior}.srmi", path_prior),
]:
    try:
        SRMI.load_to_continue_prior(
            path=path_a,
            path_model_new=path_b,
            path_append=None,
            append_condition=None,
            append_to_index=None,
        )
        raised = False
    except Exception as e:
        assert "cannot equal" in str(e), e
        raised = True
    assert raised, f"path={path_a}, path_model_new={path_b} should raise"

cont = SRMI.load_to_continue_prior(
    path=path_prior,
    path_model_new=path_next,
    path_append=None,
    append_condition=None,
    append_to_index=None,
    seed=5,
)
assert cont.is_continuing_srmi
assert cont.continuing_cols == ["y1"]
assert cont.variables == []
assert cont.storage.path_model == f"{path_next}.srmi"
assert cont.replication.seed == 5

cont.AddVariable(pmm("y2", ["x", "y1"]))
cont.run()

cont_vals = implicate_values(cont, ["id", "y1", "y2"])
for i in range(N_IMPLICATES):
    #   Implicate i continues from prior implicate i: y1 unchanged
    assert cont_vals[i].select("id", "y1").equals(prior_y1[i]), f"implicate {i + 1}: y1 changed"
    assert cont_vals[i]["y2"].null_count() == 0

#   y2's model saw implicate i's own y1 draws: where both were missing,
#   y2 tracks that implicate's y1 much more closely than the other's
both_missing = df_2023.filter(pl.col("y1").is_null() & pl.col("y2").is_null())["id"]
assert both_missing.len() > 20
for i in range(N_IMPLICATES):
    other = 1 - i
    rows = cont_vals[i].filter(pl.col("id").is_in(both_missing.implode()))
    rows_other = prior_y1[other].filter(pl.col("id").is_in(both_missing.implode()))
    corr_own = np.corrcoef(rows["y1"], rows["y2"])[0, 1]
    corr_other = np.corrcoef(rows_other["y1"], rows["y2"])[0, 1]
    logger.info(f"implicate {i + 1}: corr(y2, own y1) {corr_own:.3f}, other implicate's y1 {corr_other:.3f}")
    assert corr_own > 0.5
    assert corr_own > corr_other + 0.3

#   The prior run on disk is untouched: no y2 imputed there
reloaded_prior = SRMI.load(path_prior)
for i, d in enumerate(implicate_values(reloaded_prior, ["id", "y1"])):
    assert d.equals(prior_y1[i])
assert [v.impute_var for v in reloaded_prior.variables] == ["y1"]
#   ... and the continued run reloads from its own path
reloaded_next = SRMI.load(f"{path_next}.srmi")
for i, d in enumerate(implicate_values(reloaded_next, ["id", "y1", "y2"])):
    assert d.equals(cont_vals[i])
logger.info("load_to_continue_prior passed")


#   ============================================================
#   3. load_with_continued: prior run + the continued run's y2
#   ============================================================
combined = SRMI.load_with_continued(
    path=path_prior,
    srmi_continue=[SRMI.SRMIContinueLoad(path=f"{path_next}.srmi", varlist=["y2"])],
    filter_cond=None,
)
for i, d in enumerate(implicate_values(combined, ["id", "y1", "y2"])):
    assert d.equals(cont_vals[i]), f"implicate {i + 1}: combined != continued"

#   filter_cond keeps the continued values for some rows only, and
#   fill_null fills the rest
combined_f = SRMI.load_with_continued(
    path=path_prior,
    srmi_continue=[
        SRMI.SRMIContinueLoad(path=f"{path_next}.srmi", varlist=["y2"], fill_null=-1.0)
    ],
    filter_cond=pl.col("id") < 100,
)
d = implicate_values(combined_f, ["id", "y2"])[0]
assert (d.filter(pl.col("id") >= 100)["y2"] == -1.0).all()
assert d.filter(pl.col("id") < 100)["y2"].equals(cont_vals[0].filter(pl.col("id") < 100)["y2"])
logger.info("load_with_continued passed")


#   ============================================================
#   2. load_to_continue_prior with path_append: stack 2024's run
#   ============================================================
df_2024 = make_data(n=500, year=2024, seed=2)
path_2024 = f"{path_scratch}/py_srmi_continue_2024"
run_2024 = run_first(df_2024, path_2024)
y1_2024 = implicate_values(run_2024, ["id", "y1"])

#   A false append_condition appends nothing
cont_none = SRMI.load_to_continue_prior(
    path=path_prior,
    path_model_new=f"{path_scratch}/py_srmi_continue_none",
    path_append=[path_2024],
    append_condition=pl.col("year").max() == 2030,
    append_to_index=None,
)
for container in cont_none.df_containers:
    assert container.df.lazy().collect().height == df_2023.height

#   id repeats across years, so year joins the index
cont_both = SRMI.load_to_continue_prior(
    path=path_prior,
    path_model_new=f"{path_scratch}/py_srmi_continue_both",
    path_append=[path_2024],
    append_condition=pl.col("year").max() == 2024,
    append_to_index="year",
)
assert cont_both.index[0] == "id" and cont_both.index[-1] == "year"
for container in cont_both.df_containers:
    assert container.df.lazy().collect().height == df_2023.height + df_2024.height

cont_both.AddVariable(pmm("y2", ["x", "y1"]))
cont_both.run()
both_vals = [
    d.lazy().collect().select("year", "id", "y1", "y2").sort("year", "id")
    for d in cont_both.df_implicates
]
for i in range(N_IMPLICATES):
    d = both_vals[i]
    assert d.height == df_2023.height + df_2024.height
    assert d["y2"].null_count() == 0
    #   Each year's y1 is that year's own run's implicate i
    assert d.filter(pl.col("year") == 2023).select("id", "y1").equals(prior_y1[i])
    assert d.filter(pl.col("year") == 2024).select("id", "y1").equals(y1_2024[i])
logger.info("load_to_continue_prior with path_append passed")


#   ============================================================
#   4. Columns saved alongside each implicate
#   ============================================================
#   E.g. a statistic built from each completed implicate
for impi, df_i in zip(prior.implicates, prior.df_implicates):
    df_i = df_i.lazy().collect().with_columns(
        (pl.col("y1") > 0).alias("y1_positive"),
        (pl.col("y1") * 10).alias("stat_y1_x10"),
    )
    #   A "stat_" prefix already on the column is dropped before saving,
    #   then added back (as the file name's prefix) when loading
    impi.save_appended_cols_to_implicate(
        df=df_i, columns=["y1_positive", "stat_y1_x10"], name="stat"
    )

for impi in prior.implicates:
    path_file = f"{impi.path_appended_stat}/stat.parquet"
    assert os.path.isfile(path_file)
    assert path_file in impi.paths_full
    saved = pl.read_parquet(path_file)
    assert sorted(saved.columns) == sorted(["id", "___rownumber", "y1_positive", "y1_x10"])

appended = prior.df_implicates_with_appended_cols
for i, d in enumerate(appended):
    d = d.lazy().collect().sort("id")
    assert {"stat_y1_positive", "stat_y1_x10"} <= set(d.columns)
    assert d["stat_y1_x10"].equals((prior_y1[i]["y1"] * 10).alias("stat_y1_x10"))
    assert d["stat_y1_positive"].equals((prior_y1[i]["y1"] > 0).alias("stat_y1_positive"))
    #   Every original column is still there
    assert set(df_2023.columns) <= set(d.columns)

#   Without the flag the saved columns stay out
for d in prior.df_implicates:
    assert not any(c.startswith("stat_") for c in d.lazy().collect().columns)

#   df_implicates_by_index(i, with_appended_cols=True) and a reload see them too
one = prior.df_implicates_by_index(1, with_appended_cols=True).lazy().collect().sort("id")
assert one["stat_y1_x10"].equals((prior_y1[1]["y1"] * 10).alias("stat_y1_x10"))
reloaded = SRMI.load(path_prior)
d = reloaded.df_implicates_with_appended_cols[0].lazy().collect().sort("id")
assert d["stat_y1_x10"].equals((prior_y1[0]["y1"] * 10).alias("stat_y1_x10"))

#   A second saved set gets its own prefix
for impi in prior.implicates:
    impi.save_appended_cols_to_implicate(
        df=pl.DataFrame({"id": np.arange(df_2023.height), "flag": impi.number}),
        columns=["flag"],
        name="other",
    )
for i, d in enumerate(prior.df_implicates_with_appended_cols):
    d = d.lazy().collect()
    assert (d["other_flag"] == i + 1).all()
    assert "stat_y1_x10" in d.columns
#   A fresh process reads the saved columns back for every implicate
import subprocess
import sys

check_fresh = f"""
import polars as pl
from survey_kit.imputation.srmi import SRMI
srmi = SRMI.load({path_prior!r})
assert len(srmi.df_implicates_with_appended_cols) == {N_IMPLICATES}
for i, d in enumerate(srmi.df_implicates_with_appended_cols):
    d = d.lazy().collect().sort("id")
    assert d["other_flag"].to_list() == [i + 1] * d.height
    assert d["stat_y1_x10"].null_count() == 0
    assert (d["stat_y1_x10"] - d["y1"] * 10).abs().max() < 1e-9
print("FRESH OK")
"""
fresh = subprocess.run([sys.executable, "-c", check_fresh], capture_output=True, text=True)
assert fresh.returncode == 0 and "FRESH OK" in fresh.stdout, fresh.stderr[-2000:]

#   load_with_continued (prior + the continued run's y2) keeps them
combined = SRMI.load_with_continued(
    path=path_prior,
    srmi_continue=[SRMI.SRMIContinueLoad(path=f"{path_next}.srmi", varlist=["y2"])],
    filter_cond=None,
)
for i, d in enumerate(combined.df_implicates_with_appended_cols):
    d = d.lazy().collect().sort("id")
    assert d["stat_y1_x10"].equals((prior_y1[i]["y1"] * 10).alias("stat_y1_x10"))
    assert d["y2"].equals(cont_vals[i]["y2"])
logger.info("appended columns passed")



#   ============================================================
#   5. load_to_continue_prior brings the saved columns along
#   ============================================================
path_with = f"{path_scratch}/py_srmi_continue_with_appended"
cont_app = SRMI.load_to_continue_prior(
    path=path_prior,
    path_model_new=path_with,
    path_append=None,
    append_condition=None,
    append_to_index=None,
    seed=9,
)
assert {"y1", "stat_y1_positive", "stat_y1_x10", "other_flag"} <= set(cont_app.continuing_cols)

#   A saved column as a predictor: y2 modeled on stat_y1_x10 (10 * that
#   implicate's y1) and not y1 itself
cont_app.AddVariable(pmm("y2", ["x", "stat_y1_x10"]))
cont_app.run()

app_vals = [d.lazy().collect().sort("id") for d in cont_app.df_implicates_with_appended_cols]
for i in range(N_IMPLICATES):
    d = app_vals[i]
    assert d.select("id", "y1").equals(prior_y1[i])
    assert d["y2"].null_count() == 0
    #   Implicate i's own saved values, not another implicate's
    assert d["stat_y1_x10"].equals((prior_y1[i]["y1"] * 10).alias("stat_y1_x10"))
    assert d["other_flag"].to_list() == [i + 1] * d.height
    #   The predictor carried implicate i's y1 into y2
    rows = d.filter(pl.col("id").is_in(both_missing.implode()))
    rows_other = prior_y1[1 - i].filter(pl.col("id").is_in(both_missing.implode()))
    corr_own = np.corrcoef(rows["y1"], rows["y2"])[0, 1]
    corr_other = np.corrcoef(rows_other["y1"], rows["y2"])[0, 1]
    logger.info(f"implicate {i + 1} via stat_y1_x10: corr(y2, own y1) {corr_own:.3f}, other {corr_other:.3f}")
    assert corr_own > 0.5 and corr_own > corr_other + 0.3
    #   ... and they're part of the continued run's data
    plain = cont_app.df_implicates[i].lazy().collect()
    assert {"stat_y1_x10", "other_flag"} <= set(plain.columns)

#   A fresh load of the continued run has them, and continuing from it
#   again keeps y1, the saved columns and y2
reloaded_app = SRMI.load(f"{path_with}.srmi")
for i, d in enumerate(reloaded_app.df_implicates_with_appended_cols):
    assert d.lazy().collect().sort("id").select(app_vals[i].columns).equals(app_vals[i])
cont_again = SRMI.load_to_continue_prior(
    path=f"{path_with}.srmi",
    path_model_new=f"{path_scratch}/py_srmi_continue_again",
    path_append=None,
    append_condition=None,
    append_to_index=None,
)
assert {"y1", "y2", "stat_y1_x10", "other_flag"} <= set(cont_again.continuing_cols)

#   With path_append, each run's own saved columns come along for its rows
cont_app_both = SRMI.load_to_continue_prior(
    path=path_prior,
    path_model_new=f"{path_scratch}/py_srmi_continue_with_appended_both",
    path_append=[path_2024],
    append_condition=None,
    append_to_index="year",
)
cont_app_both.AddVariable(pmm("y2", ["x", "y1"]))
cont_app_both.run()
for i, d in enumerate(cont_app_both.df_implicates):
    d = d.lazy().collect()
    d_2023 = d.filter(pl.col("year") == 2023).sort("id")
    assert d_2023["stat_y1_x10"].equals((prior_y1[i]["y1"] * 10).alias("stat_y1_x10"))
    #   2024's run saved none, so its rows have none
    assert d.filter(pl.col("year") == 2024)["stat_y1_x10"].null_count() == df_2024.height
logger.info("load_to_continue_prior with saved columns passed")


#   ============================================================
#   6. pipe: merge on a file with a new variable and impute it
#   ============================================================
truth = (
    RandomData(n_rows=800, seed=21)
    .index("id")
    .normal("x")
    .normal("e1")
    .normal("ez")
    .float("u1", 0, 1)
    .float("uz", 0, 1)
    .to_df(compress=False)
    .with_columns(
        y1=pl.col("x") + pl.col("e1"),
        z=10 + 2 * pl.col("x") + pl.col("ez"),
        #   Half are in the new file, more often when x is high
        in_file=pl.col("uz") < 1 / (1 + (-pl.col("x")).exp()),
    )
)
df_survey = truth.select("id", "x", y1=pl.when(pl.col("u1") > 0.3).then("y1"))
df_new = truth.filter("in_file").select("id", "z").sort("z")

path_original = f"{path_scratch}/py_srmi_continue_original"
path_z = f"{path_scratch}/py_srmi_continue_new_file"
original = run_first(df_survey, path_original)
original_y1 = implicate_values(original, ["id", "y1"])


def files_in(path: str) -> dict[str, bytes]:
    files = [os.path.join(root, f) for root, _, names in os.walk(path) for f in names]
    return {f: open(f, "rb").read() for f in files}


files_before = files_in(f"{path_original}.srmi")


def merge_file(df, df_file):
    return join_list([df, df_file], on="id", how="left")


cont_z = SRMI.load_to_continue_prior(
    path=path_original,
    path_model_new=path_z,
    path_append=None,
    append_condition=None,
    append_to_index=None,
    seed=5,
)
cont_z.pipe(merge_file, {"df_file": df_new})
cont_z.AddVariable(pmm("z", ["x"]))
cont_z.run()
assert files_in(f"{path_original}.srmi") == files_before, "continuing changed the original run"

z_vals = implicate_values(cont_z, ["id", "y1", "z"])
for i, d in enumerate(z_vals):
    assert d.height == truth.height
    assert d.select("id", "y1").equals(original_y1[i])
    assert d["z"].null_count() == 0
    observed = d.join(df_new, on="id", suffix="_file")
    assert observed.height == df_new.height
    assert (observed["z"] == observed["z_file"]).all()
    #   Those in the file have a higher z: the imputed ones correct for it
    logger.info(f"mean z: true {truth['z'].mean():.3f}, in the file {df_new['z'].mean():.3f}, imputed {d['z'].mean():.3f}")
    assert abs(d["z"].mean() - truth["z"].mean()) < 0.3 < df_new["z"].mean() - truth["z"].mean()
assert not z_vals[0]["z"].equals(z_vals[1]["z"])

#   Saving z with the original's implicates only adds files there
cont_append = SRMI.load_to_continue_prior(
    path_original,
    path_model_new=f"{path_z}_append",
    seed=5,
    append_to_original=["z"],
    append_prefix="new",
)
cont_append.pipe(merge_file, {"df_file": df_new})
cont_append.AddVariable(pmm("z", ["x"]))
assert files_in(f"{path_original}.srmi") == files_before
cont_append.run()
files_after = files_in(f"{path_original}.srmi")
assert {f: files_after.get(f) for f in files_before} == files_before
added = {f.split("appended")[-1] for f in set(files_after) - set(files_before)}
assert added == {f"/{i + 1}/new.parquet" for i in range(N_IMPLICATES)}, added
for i, d in enumerate(SRMI.load(path_original).df_implicates_with_appended_cols):
    d = d.lazy().collect().sort("id")
    assert d.select("id", "y1", z="new_z").equals(z_vals[i])
#   A run that's loaded again knows what to save, and one that continues it doesn't
assert SRMI.load(f"{path_z}_append").append_to_original["columns"] == ["z"]
assert SRMI.load_to_continue_prior(f"{path_z}_append", f"{path_z}_append_next").append_to_original is None

for settings, problem in [
    (dict(append_to_original=["z"]), "needs append_prefix"),
    (dict(append_prefix="new"), "is for append_to_original"),
    (dict(append_to_original=["z"], append_prefix="new", path_append=[path_2024]), "path_append"),
]:
    try:
        SRMI.load_to_continue_prior(path_original, f"{path_z}_not_run", **settings)
        raised = ""
    except Exception as e:
        raised = str(e)
    assert problem in raised, (settings, raised)

logger.info("append_to_original passed")


#   ============================================================
#   7. By default, each continued run gets its own new folder
#   ============================================================
path_default = f"{path_original}_continued"
for folder in [path_default, f"{path_default}_2"]:
    shutil.rmtree(f"{folder}.srmi", ignore_errors=True)
files_before = files_in(f"{path_original}.srmi")
#   (with or without the ".srmi")
continued = [
    SRMI.load_to_continue_prior(path_i, seed=5)
    for path_i in [path_original, f"{path_original}.srmi"]
]
assert [c.storage.path_model for c in continued] == [f"{path_default}.srmi", f"{path_default}_2.srmi"]
continued[0].pipe(merge_file, {"df_file": df_new})
continued[0].AddVariable(pmm("z", ["x"]))
continued[0].run()
assert os.path.isfile(f"{path_default}.srmi/logs/run.log")
assert os.path.isfile(f"{path_default}.srmi/logs/1/001.0001.z.log")
assert files_in(f"{path_original}.srmi") == files_before, "continuing changed the original run"
for i, d in enumerate(implicate_values(SRMI.load(path_default), ["id", "y1", "z"])):
    assert d.equals(z_vals[i])
logger.info("default folder for a continued run passed")


#   ============================================================
#   8. Which version of a column is used
#   ============================================================
df_totals = df_survey.with_columns(total=pl.col("x") + pl.col("y1"))
path_totals = f"{path_scratch}/py_srmi_continue_totals"
run_first(df_totals, path_totals)
#   Only asked of those with x > 0, and half of them answered
df_asked = truth.select(
    "id",
    asked=pl.when((pl.col("x") > 0) & (pl.col("uz") < 0.5)).then(pl.col("z")),
    amount=pl.when(pl.col("u1") < 0.6).then(pl.when(pl.col("ez") > 0).then(pl.col("z")).otherwise(0.0)),
)


def with_totals(df):
    return join_list([df, df_asked], on="id", how="left").with_columns(
        total=pl.col("x") + pl.col("y1"), y1_x2=pl.col("y1") * 2
    )


cont_totals = SRMI.load_to_continue_prior(path_totals, path_model_new=f"{path_totals}_next", seed=5)
cont_totals.pipe(with_totals)
regression = dict(modeltype=Variable.ModelType.Regression, model=["x", "y1"])
cont_totals.add("asked", universe=pl.col("x") > 0, no_value=0, **regression)
cont_totals.add_two_part("amount", yn_var="any_amount", **regression)
#   total and y1_x2 have no missing values once y1 is imputed: a regression can use them
cont_totals.AddVariable(pmm("z", ["total", "y1_x2"]))
cont_totals.df = join_list([cont_totals.df, df_new], on="id", how="left")
cont_totals.run()
for d in cont_totals.df_implicates:
    d = d.lazy().collect().sort("id")
    assert d.height == truth.height
    assert np.allclose(d["total"], d["x"] + d["y1"]) and np.allclose(d["y1_x2"], d["y1"] * 2)
    assert d["asked"].null_count() == 0 and d["z"].null_count() == 0
    assert (d.filter(pl.col("x") <= 0)["asked"] == 0).all()
    assert d["any_amount"].null_count() == 0
    assert (d["any_amount"] == (d["amount"] != 0)).all()
    #   What was reported is unchanged
    for column in ["asked", "amount"]:
        reported = d.join(df_asked.select("id", reported=column), on="id").drop_nulls("reported")
        assert (reported[column] == reported["reported"]).all()
logger.info("columns from the implicates passed")


#   ============================================================
#   9. Tuning a continued run uses the first implicate
#   ============================================================
def add_file(df):
    return join_list([df, df_new.with_columns(z2=-pl.col("z"))], on="id", how="left")


def continue_tuned(name: str, variables: list[Variable], parallel=None) -> tuple[SRMI, str]:
    #   Saved settings would be used again
    shutil.rmtree(f"{path_scratch}/py_srmi_continue_tuned_{name}.srmi", ignore_errors=True)
    run = SRMI.load_to_continue_prior(
        path=path_original,
        path_model_new=f"{path_scratch}/py_srmi_continue_tuned_{name}",
        path_append=None,
        append_condition=None,
        append_to_index=None,
        seed=5,
    )
    run.pipe(add_file)
    run.parallel = SRMI.Parallel(enabled=parallel is not None, call_inputs=parallel)
    for v in variables:
        run.AddVariable(v)
    with capture_global_log() as get_log:
        run.run()
        log = get_log()
    return run, log


#   What the tuner is given: the first implicate's y1, for everyone with a z
tuned_on = []
run_estimator = Tuner.run_estimator


def spy(self, estimator, X, y, **kwargs):
    tuned_on.append(pl.DataFrame({"y1": np.asarray(X["y1"]), "z": np.asarray(y)}))
    return run_estimator(self, estimator=estimator, X=X, y=y, **kwargs)


Tuner.run_estimator = spy
continue_tuned(
    "forest",
    [
        Variable(
            impute_var="z",
            model=["x", "y1"],
            modeltype=Variable.ModelType.RandomForest,
            parameters=Parameters.RandomForest(
                tune=True, tuner=Tuner(HyperparameterSpace(max_depth=IntRange(2, 4)), n_trials=1, seed=1)
            ),
        )
    ],
)
Tuner.run_estimator = run_estimator
expected = df_new.join(original_y1[0], on="id").select("y1", "z").sort("z")
assert len(tuned_on) == 1
assert np.allclose(tuned_on[0].sort("z").to_numpy(), expected.to_numpy())


#   Two at a time in other processes: the same settings, with the same score
def tuned_lightgbm(name: str, parallel=None) -> tuple[dict, str]:
    tuner = Tuner(
        HyperparameterSpace(num_leaves=IntRange(2, 8), num_iterations=IntRange(5, 50)), n_trials=2, seed=1
    )
    run, log = continue_tuned(
        name,
        [
            Variable(
                impute_var=v,
                model=["x", "y1"],
                modeltype=Variable.ModelType.LightGBM,
                parameters=Parameters.LightGBM(tune=True, tuner=tuner),
            )
            for v in ["z", "z2"]
        ],
        parallel,
    )
    saved = {}
    for v in ["z", "z2"]:
        with open(f"{run.storage.path_model}/tuning/{v}/model.json") as f:
            about = json.load(f)
        saved[v] = (about["settings"], about["score"])
    return saved, log


one_at_a_time, _ = tuned_lightgbm("one_at_a_time")
two_at_a_time, log = tuned_lightgbm(
    "two_at_a_time", CallInputs.budget(max_cpus=6, max_mem_in_mb=4000, mem_per_job_mb=2000)
)
assert "Tuning again" not in log, log
for v, (settings, score) in one_at_a_time.items():
    assert two_at_a_time[v][0] == settings and np.isclose(two_at_a_time[v][1], score), (two_at_a_time, one_at_a_time)
logger.info("tuning a continued run passed")

logger.info("srmi_continue.py: ALL OK")
