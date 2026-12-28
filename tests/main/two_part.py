"""
Variable.two_part() (semicontinuous / hurdle imputation) end to end.

Every case checks, per implicate:
  - nothing left null in value (or a caller-owned yn)
  - observed values untouched (value, and a caller-owned yn)
  - the hurdle holds: yn False <=> value == value_if_no (0, or null
    with value_if_no=None)
  - a two_part-created scratch yn column is dropped at the end
  - imputed share-nonzero and mean|nonzero on the missing rows are close
    to the held-out truth (MAR data, so a working model should recover it)
"""

from __future__ import annotations

import os
import shutil

import numpy as np
import narwhals as nw
import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config

path_scratch = config.path_temp_files
n_rows = 3_000

set_seed(20261209)
rng = RandomNumberGenerator()

x1 = rng.normal(size=n_rows)
x2 = rng.normal(size=n_rows)
has_true = (rng.normal(size=n_rows) + 0.8 * x1 > 0.3)
amount_true = np.where(
    has_true,
    np.exp(9 + 0.5 * x1 + 0.3 * x2 + 0.5 * rng.normal(size=n_rows)),
    0.0,
)

#   MAR on x2 - amount missing more often when x2 is high
missing_amount = rng.random(n_rows) < np.where(x2 > 0, 0.35, 0.15)
#   flag missing for a separate (smaller) set of rows, overlapping some of
#       the missing-amount rows and some observed-amount rows
missing_flag = rng.random(n_rows) < 0.10

df_truth = pl.DataFrame(
    dict(
        person_id=range(n_rows),
        x1=x1,
        x2=x2,
        x1_bin=np.digitize(x1, [-1, 0, 1]),
        x2_bin=np.digitize(x2, [-1, 0, 1]),
        has_true=has_true,
        amount_true=amount_true,
        missing_amount=missing_amount,
        missing_flag=missing_flag,
    )
)

df_base = df_truth.select(
    "person_id",
    "x1",
    "x2",
    "x1_bin",
    "x2_bin",
    pl.when(pl.col("missing_amount"))
    .then(None)
    .otherwise(pl.col("amount_true"))
    .alias("amount"),
)

truth_missing = df_truth.filter(pl.col("missing_amount"))
true_share = truth_missing["has_true"].mean()
true_mean_pos = truth_missing.filter(pl.col("has_true"))["amount_true"].mean()
logger.info(
    f"truth on missing-amount rows: share nonzero={true_share:.3f}, "
    f"mean|nonzero={true_mean_pos:,.0f}"
)

failures: list[str] = []


def check(case: str, cond: bool, message: str):
    if not cond:
        failures.append(f"[{case}] {message}")
        logger.error(f"[{case}] FAIL: {message}")


def run_case(
    case: str,
    df_in: pl.DataFrame,
    variables: list[Variable] | None = None,
    srmi: SRMI | None = None,
    yn_col: str | None = None,
    yn_created: bool = True,
    n_implicates: int = 2,
    n_iterations: int = 2,
    share_tol: float = 0.07,
    mean_tol: float = 0.20,
    no_is_null: bool = False,
):
    logger.info(f"========== {case} ==========")
    if srmi is None:
        srmi = SRMI(
            df=df_in,
            variables=variables,
            replication=SRMI.Replication(
                n_implicates=n_implicates, n_iterations=n_iterations
            ),
            parallel=SRMI.Parallel(enabled=False),
            bootstrap=SRMI.Bootstrap(enabled=True),
            storage=SRMI.Storage(
                path_model=f"{path_scratch}/py_two_part_{case}", force_start=True
            ),
        )
    try:
        srmi.run()
    except Exception as e:
        logger.exception(f"[{case}] run() raised")
        failures.append(f"[{case}] run() raised {type(e).__name__}: {e}")
        return

    df_obs = df_in.select("person_id", pl.col("amount").alias("amount_obs"))
    #   "yes", by the test's own reading: amount nonzero, or with "no"
    #       stored as missing, amount present
    if no_is_null:
        amount_yes = pl.col("amount").is_not_null()
    else:
        amount_yes = pl.col("amount") != 0
    if yn_col is not None and not yn_created:
        df_obs = df_obs.with_columns(df_in[yn_col].alias("yn_obs"))

    for i, imp in enumerate(srmi.implicates, start=1):
        out = nw.from_native(imp.df).lazy().collect().to_native()
        tag = f"{case} imp{i}"

        if yn_created and yn_col is not None:
            check(tag, yn_col not in out.columns, f"scratch {yn_col} not dropped")

        if not no_is_null:
            check(
                tag,
                out["amount"].null_count() == 0,
                f"{out['amount'].null_count()} amount still null",
            )

        j = (
            out.join(df_obs, on="person_id")
            .join(df_truth.select("person_id", "missing_amount"), on="person_id")
        )

        changed = j.filter(
            pl.col("amount_obs").is_not_null()
            & pl.col("amount").ne_missing(pl.col("amount_obs"))
        )
        check(tag, changed.height == 0, f"{changed.height} observed amounts changed")

        if yn_col is not None and not yn_created:
            yn_bool = pl.col(yn_col).cast(pl.Boolean)
            check(
                tag,
                out[yn_col].null_count() == 0,
                f"{out[yn_col].null_count()} {yn_col} still null",
            )
            changed_yn = j.filter(
                pl.col("yn_obs").is_not_null()
                & (pl.col(yn_col).cast(pl.Boolean) != pl.col("yn_obs").cast(pl.Boolean))
            )
            check(tag, changed_yn.height == 0, f"{changed_yn.height} observed yn changed")
            bad = j.filter(yn_bool != amount_yes.fill_null(False))
            check(tag, bad.height == 0, f"{bad.height} rows violate the yn <=> amount hurdle")

        imp_rows = j.filter(pl.col("missing_amount"))
        share = imp_rows.select(amount_yes.fill_null(False).mean()).item()
        mean_pos = imp_rows.filter(amount_yes)["amount"].mean()
        neg = imp_rows.filter(pl.col("amount") < 0).height
        logger.info(
            f"[{tag}] imputed share nonzero={share:.3f} (truth {true_share:.3f}), "
            f"mean|nonzero={mean_pos:,.0f} (truth {true_mean_pos:,.0f}), "
            f"negative={neg}"
        )
        check(
            tag,
            abs(share - true_share) < share_tol,
            f"share nonzero {share:.3f} vs truth {true_share:.3f}",
        )
        check(
            tag,
            mean_pos is not None
            and abs(mean_pos / true_mean_pos - 1) < mean_tol,
            f"mean|nonzero {mean_pos} vs truth {true_mean_pos:,.0f}",
        )


yn_scratch = "___amount_yn___"
model = ["x1", "x2"]

# ---------------------------------------------------------------------------
#   A: two_part creates the y/n column, across modeltypes
# ---------------------------------------------------------------------------
for name, modeltype, parameters, kwargs in [
    ("regression", Variable.ModelType.Regression, Parameters.Regression(), {}),
    ("lightgbm", Variable.ModelType.LightGBM, Parameters.LightGBM(), {}),
    (
        "lightgbm_quantiles",
        Variable.ModelType.LightGBM,
        Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]),
        {},
    ),
    ("randomforest", Variable.ModelType.RandomForest, Parameters.RandomForest(), {}),
    ("two_sample", Variable.ModelType.TwoSampleRegression, Parameters.TwoSampleRegression(bins=5), {}),
    (
        "hotdeck_yn_model",
        Variable.ModelType.HotDeck,
        Parameters.HotDeck(model_list=[["x1_bin", "x2_bin"], ["x1_bin"]]),
        dict(yn_model=["x1_bin"]),
    ),
]:
    df_a, vars_a = Variable.two_part(
        df=df_base,
        impute_var="amount",
        model=model if modeltype != Variable.ModelType.HotDeck else [],
        modeltype=modeltype,
        parameters=parameters,
        **kwargs,
    )
    check(name, len(vars_a) == 2, f"expected [yn, value], got {len(vars_a)} vars")
    if modeltype == Variable.ModelType.LightGBM:
        #   yn is a binary model even when value is quantile regression
        yn_params = vars_a[0].parameters
        check(
            name,
            yn_params["parameters"].get("objective") == "binary"
            and not yn_params.get("quantiles"),
            f"yn LightGBM not binary: objective="
            f"{yn_params['parameters'].get('objective')}, "
            f"quantiles={yn_params.get('quantiles')}",
        )
    run_case(f"created_{name}", df_a, vars_a, yn_col=yn_scratch, yn_created=True)

# ---------------------------------------------------------------------------
#   B: caller-owned, fully observed, int-coded 0/1 flag
# ---------------------------------------------------------------------------
df_b = df_base.with_columns(
    df_truth["has_true"].cast(pl.Int8).alias("has_amount")
)
df_b, vars_b = Variable.two_part(
    df=df_b,
    impute_var="amount",
    model=model,
    modeltype=Variable.ModelType.LightGBM,
    parameters=Parameters.LightGBM(),
    yn_var="has_amount",
)
check("yn_given_observed", len(vars_b) == 1, f"expected [value], got {len(vars_b)}")
#   share check is meaningless here (flag observed = truth), but keep it on
run_case("yn_given_observed", df_b, vars_b, yn_col="has_amount", yn_created=False)

# ---------------------------------------------------------------------------
#   C: caller-owned flag with its own missingness - including rows where the
#      amount IS observed but the flag isn't (flag is then determined by the
#      amount and must not overwrite it)
# ---------------------------------------------------------------------------
for flag_dtype in [pl.Boolean, pl.Int8]:
    df_c = df_base.with_columns(
        pl.when(df_truth["missing_flag"])
        .then(None)
        .otherwise(df_truth["has_true"].cast(flag_dtype))
        .alias("has_amount")
    )
    df_c, vars_c = Variable.two_part(
        df=df_c,
        impute_var="amount",
        model=model,
        modeltype=Variable.ModelType.LightGBM,
        parameters=Parameters.LightGBM(),
        yn_var="has_amount",
    )
    run_case(
        f"yn_given_partial_{flag_dtype}",
        df_c,
        vars_c,
        yn_col="has_amount",
        yn_created=False,
    )

# ---------------------------------------------------------------------------
#   E: value_if_no=None - "no" stored as missing, and 0 a real value for
#      some "yes" rows (rounded to 0 here), which must survive untouched;
#      without yn_var it's an error (a null can't tell "no" from missing)
# ---------------------------------------------------------------------------
amount_e = (
    pl.when(~df_truth["has_true"])
    .then(None)
    .when(pl.col("person_id") % 10 == 0)
    .then(0.0)
    .otherwise(df_truth["amount_true"])
)
df_e = df_base.with_columns(
    pl.when(df_truth["missing_amount"]).then(None).otherwise(amount_e).alias("amount"),
    pl.when(df_truth["missing_flag"])
    .then(None)
    .otherwise(df_truth["has_true"])
    .alias("has_amount"),
)
n_zero_yes = df_e.filter(pl.col("amount") == 0).height
check("no_is_null", n_zero_yes > 0, "test data has no observed 0 on a yes row")
df_e, vars_e = Variable.two_part(
    df=df_e,
    impute_var="amount",
    model=model,
    modeltype=Variable.ModelType.LightGBM,
    parameters=Parameters.LightGBM(),
    yn_var="has_amount",
    value_if_no=None,
)
#   share/mean truth includes the zeroed yes rows' real amounts - loosen
#       the mean (a tenth of yes rows are 0 in the data, not in the truth)
run_case(
    "no_is_null",
    df_e,
    vars_e,
    yn_col="has_amount",
    yn_created=False,
    no_is_null=True,
    mean_tol=0.25,
)
try:
    Variable.two_part(
        df=df_base,
        impute_var="amount",
        model=model,
        modeltype=Variable.ModelType.LightGBM,
        parameters=Parameters.LightGBM(),
        value_if_no=None,
    )
    check("no_is_null_no_yn", False, "value_if_no=None without yn_var didn't raise")
except ValueError:
    pass

# ---------------------------------------------------------------------------
#   D: SRMI.simple_model(yn_pairs=...) - the path most users hit
# ---------------------------------------------------------------------------
df_d = df_base.with_columns(
    pl.when(df_truth["missing_flag"])
    .then(None)
    .otherwise(df_truth["has_true"].cast(pl.Int8))
    .alias("has_amount")
).drop("x1_bin", "x2_bin")
srmi_d = SRMI.simple_model(
    df=df_d,
    index="person_id",
    yn_pairs={"amount": "has_amount"},
    replication=SRMI.Replication(n_implicates=2, n_iterations=2),
    parallel=SRMI.Parallel(enabled=False),
    bootstrap=SRMI.Bootstrap(enabled=True),
    storage=SRMI.Storage(
        path_model=f"{path_scratch}/py_two_part_simple_model", force_start=True
    ),
)
run_case(
    "simple_model_yn_pairs",
    df_d,
    srmi=srmi_d,
    yn_col="has_amount",
    yn_created=False,
)

# ---------------------------------------------------------------------------
#   F: TwoSampleRegression - both models saved from one file, and loaded for
#      another where neither the y/n nor the amount is ever observed
# ---------------------------------------------------------------------------
saved = f"{path_scratch}/py_two_part_two_sample_saved"
shutil.rmtree(saved, ignore_errors=True)


def two_sample(case, df, **parameters):
    srmi = SRMI(
        df=df,
        index=["person_id"],
        n_implicates=1,
        n_iterations=1,
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=False),
        storage=SRMI.Storage(path_model=f"{path_scratch}/py_two_part_{case}", force_start=True),
    )
    srmi.add_two_part(
        "amount",
        yn_var="has_amount",
        model=model,
        modeltype=Variable.ModelType.TwoSampleRegression,
        parameters=Parameters.TwoSampleRegression(**parameters),
    )
    srmi.run()
    return nw.from_native(srmi.implicates[0].df).lazy().collect().to_native()


two_sample("two_sample_save", df_base, path_save=saved)
for name in ["has_amount", "amount"]:
    check("two_sample_save", os.path.isfile(f"{saved}/{name}/betas.csv"), f"no saved model for {name}")

df_f = df_base.with_columns(amount=pl.lit(None, pl.Float64))
out = two_sample("two_sample_load", df_f, path_load=saved, load_from_save=True)
yes = pl.col("amount") != 0
check("two_sample_load", out["amount"].null_count() == 0, "amount still null")
check("two_sample_load", out.filter(yes != pl.col("has_amount")).height == 0, "the y/n and the amount disagree")
share, share_true = out.select(yes.mean()).item(), float(has_true.mean())
mean, mean_true = out.filter(yes)["amount"].mean(), float(amount_true[has_true].mean())
logger.info(f"[two_sample_load] share {share:.3f} (truth {share_true:.3f}), mean {mean:,.0f} ({mean_true:,.0f})")
check("two_sample_load", abs(share - share_true) < 0.07, f"share {share:.3f} vs {share_true:.3f}")
check("two_sample_load", abs(mean / mean_true - 1) < 0.2, f"mean {mean:,.0f} vs {mean_true:,.0f}")

try:
    Variable.two_part(
        df=df_base,
        impute_var="amount",
        model=model,
        modeltype=Variable.ModelType.TwoSampleRegression,
        parameters=Parameters.TwoSampleRegression(is_boolean=True),
    )
    check("two_sample_boolean", False, "is_boolean=True for the amount didn't raise")
except ValueError:
    pass

# ---------------------------------------------------------------------------
logger.info("========== SUMMARY ==========")
if failures:
    for f in failures:
        logger.error(f)
    raise AssertionError(f"{len(failures)} two_part check(s) failed")
logger.info("all two_part checks passed")
