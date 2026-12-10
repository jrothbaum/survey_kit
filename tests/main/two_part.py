"""
Variable.two_part() (semicontinuous / hurdle imputation) end to end.

Every case checks, per implicate:
  - nothing left null in value (or a caller-owned yn)
  - observed values untouched (value, and a caller-owned yn)
  - the hurdle holds: yn False <=> value == 0
  - a two_part-created scratch yn column is dropped at the end
  - imputed share-nonzero and mean|nonzero on the missing rows are close
    to the held-out truth (MAR data, so a working model should recover it)
"""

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
    if yn_col is not None and not yn_created:
        df_obs = df_obs.with_columns(df_in[yn_col].alias("yn_obs"))

    for i, imp in enumerate(srmi.implicates, start=1):
        out = nw.from_native(imp.df).lazy().collect().to_native()
        tag = f"{case} imp{i}"

        if yn_created and yn_col is not None:
            check(tag, yn_col not in out.columns, f"scratch {yn_col} not dropped")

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
            & (pl.col("amount") != pl.col("amount_obs"))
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
            bad = j.filter(yn_bool != (pl.col("amount") != 0))
            check(tag, bad.height == 0, f"{bad.height} rows violate yn <=> amount!=0")

        imp_rows = j.filter(pl.col("missing_amount"))
        share = (imp_rows["amount"] != 0).mean()
        mean_pos = imp_rows.filter(pl.col("amount") != 0)["amount"].mean()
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
    ("pmm", Variable.ModelType.pmm, Parameters.pmm(), {}),
    ("lightgbm", Variable.ModelType.LightGBM, Parameters.LightGBM(), {}),
    ("randomforest", Variable.ModelType.RandomForest, Parameters.RandomForest(), {}),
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
logger.info("========== SUMMARY ==========")
if failures:
    for f in failures:
        logger.error(f)
    raise AssertionError(f"{len(failures)} two_part check(s) failed")
logger.info("all two_part checks passed")
