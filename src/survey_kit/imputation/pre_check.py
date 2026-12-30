"""
SRMI.pre_check(): before the run, look for predictors that could cause problems.

- Those that give a variable away. A column that's calculated from it, or only
  asked of some of its values, predicts it almost perfectly where both are
  known, and is no help where the variable is missing: find().
- Categories with few people in many of them: small_categories().
- A partner or household member who wasn't asked, and looks like one who said no: others_not_asked().
"""

from __future__ import annotations

import lightgbm as lgb
import narwhals as nw
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from .. import logger
from ..orchestration.config import Config
from ..utilities.dataframe import apply_expr
from .add_variables import _GROUPED_MODELS
from .groups import changed_by, with_others
from .utilities.small_categories import many_small

THRESHOLD = 0.9
MAX_ROWS = 5_000
#   Too few to say anything about: rows, or rows without the most common value
MIN_ROWS = 100
MIN_CLASS = 20
#   Name the predictors with at least this share of the model's importance
IMPORTANT = 0.2
#   How different the answers have to be if a partner said no and if they weren't asked
DIFFERENT = 0.1
ROUNDS = 30
#   More threads are slower on this few rows, and far slower on a busy computer
MAX_THREADS = 2
#   The category settings are for small files (by default, categories need 100 rows)
PARAMETERS = dict(
    verbose=-1, num_leaves=15, min_data_in_leaf=10, learning_rate=0.2, seed=1, deterministic=True,
    min_data_per_group=10, cat_smooth=1, cat_l2=1,
)

def find(srmi, predictors_of, threshold: float = THRESHOLD) -> tuple[list[dict], list[str]]:
    """
    Two checks of each variable, on its universe:

    - follow-ups: predictors that are always 0 or missing when it's a "no",
      like hours for people who didn't work
    - one LightGBM model with all of its predictors. If it's over the
      threshold, the importances say which ones are behind it. Scored on the
      half of the rows it wasn't fit on: the AUC for a y/n or category (its
      most common value), and the R2 for the rank of a number.

    If one answer is rare, a random sample would have almost none of it, so
    its rows are kept first (the AUC doesn't depend on how common each is).
    And an AUC from a few of them can be high by chance, so it's the low end of
    its confidence interval that has to be over the threshold.

    One variable at a time in this process, with MAX_THREADS or the SRMI's
    max_cpus if that's fewer: starting jobs would take longer than the checks.

    Returns
    -------
    tuple[list[dict], list[str]]
        One dict for each variable with something to say: variable,
        follow_ups, score, measure and important (the predictors behind a
        score over the threshold, otherwise empty). And the variables whose
        check failed.
    """
    df = nw.from_native(srmi.df).lazy().collect().to_native()
    checks = {}
    for variable in srmi.variables:
        name = variable.impute_var
        #   (___: made by SRMI, e.g. "the same amount as the partner's?")
        if name.startswith("___") or name not in df.columns:
            continue
        predictors, _ = checks.setdefault(name, ([], variable.sample.Where))
        #   (someone else's answer to the same question can be close to it, but isn't made from it)
        #   (nor is a household's summary, which leaves the person out in the model of anything that it uses)
        changed = changed_by(variable)
        skip = {name, *(c for g in srmi.groups.values() for v in changed for c in g.summaries_of(v))}
        skip |= {group.others_name(g, name) for g, group in srmi.groups.items()}
        predictors += [p for p in predictors_of(variable) if p in df.columns and p not in skip and p not in predictors]

    threads = min(Config().cpus, MAX_THREADS)
    if srmi.parallel.enabled and srmi.parallel.call_inputs is not None and srmi.parallel.call_inputs.max_cpus > 0:
        threads = min(threads, srmi.parallel.call_inputs.max_cpus)

    #   Codes (see SRMI.add_category) aren't amounts
    codes = [c for c, order in getattr(srmi, "categories", {}).items() if order is None]
    found, failed = [], []
    for name, (predictors, where) in checks.items():
        #   It's only a check: a problem in it shouldn't stop the others
        try:
            asked = df if where is None else apply_expr(df, "filter", where)
            rows = _sample(asked.filter(pl.col(name).is_not_null()).select(name, *predictors), name)
            found += check(rows, name, threshold, threads, codes)
        except Exception as error:
            logger.info(f"     {name}: {type(error).__name__}: {error}")
            failed.append(name)
    return found, failed


def _sample(rows: pl.DataFrame, name: str) -> pl.DataFrame:
    """Up to MAX_ROWS in random order, half of them (if there are enough) without the most common value."""
    #   A fixed seed of its own: the check doesn't change the imputations
    rows = rows.sample(fraction=1, shuffle=True, seed=1)
    if rows.height <= MAX_ROWS:
        return rows
    common = rows[name] == _most_common(rows[name])
    n_other = min(int((~common).sum()), max(MAX_ROWS // 2, MAX_ROWS - int(common.sum())))
    kept = pl.concat([rows.filter(~common).head(n_other), rows.filter(common).head(MAX_ROWS - n_other)])
    return kept.sample(fraction=1, shuffle=True, seed=1)


def check(rows: pl.DataFrame, name: str, threshold: float, threads: int, codes: list[str] = ()) -> list[dict]:
    """One variable (the predictors are every other column): a dict if there's something to say."""
    as_text = rows.with_columns(pl.col(c).cast(pl.String) for c in codes if c in rows.columns)
    y, binary = _target(as_text[name])
    if y is None:
        return []
    predictors = [c for c in rows.columns if c != name and rows[c].n_unique() > 1]
    if not predictors:
        return []
    follow_ups = [c for c in predictors if _follow_up(rows[name], rows[c])]
    score, low, importance = _model(as_text.select(predictors), y, binary, threads)
    important = []
    if low >= threshold:
        important = [c for c, share in sorted(importance.items(), key=lambda i: -i[1]) if share >= IMPORTANT]
    if not (follow_ups or important):
        return []
    measure = "AUC" if binary else "R2"
    return [dict(variable=name, follow_ups=follow_ups, important=important, score=score, measure=measure)]


def messages(found: list[dict]) -> list[dict]:
    """One warning per variable: variable, predictors and message."""
    out = []
    for f in found:
        name = f["variable"]
        message = f"Predictors may give {name} away."
        if f["follow_ups"]:
            message += (
                f" Always 0 or missing when {name} is a no: {', '.join(f['follow_ups'])}. If it was only asked after a "
                f'yes, add it with universe="{name}" (or add_two_part() for an amount). If it\'s calculated from '
                f"{name} or its follow-ups, leave it out of the model for {name}."
            )
        other = [p for p in f["important"] if p not in f["follow_ups"]]
        if other:
            message += (
                f" Almost perfectly predicted ({f['measure']} {f['score']:.2f}), mostly by {', '.join(other)}. Was "
                f"{name} only asked of some people? Then set its universe=. Or is one calculated from the other? "
                f"Then leave it out of the model for {name}."
            )
        out.append(dict(variable=name, predictors=f["follow_ups"] + other, message=message))
    return out


def small_categories(srmi, predictors_of) -> list[dict]:
    """
    Predictors with many small categories, in the model of a variable that
    could have them in group_levels= instead: variable, predictors and
    message, for each variable with any.
    """
    models = [
        (v, predictors_of(v)) for v in srmi.variables
        if not v.impute_var.startswith("___") and getattr(v.modeltype, "name", "") in _GROUPED_MODELS
    ]  # fmt: skip
    #   (the variables' own include a partner's: see add_variables._use_categories())
    categories = {**(getattr(srmi, "categories", None) or {})}
    for variable, _ in models:
        categories.update(getattr(variable, "categories", None) or {})
    leave_out = "in_every_model=False if it's imputed, or take it out of predictors=."
    if getattr(srmi, "simple_model_records", None):
        leave_out = "exclude_global= in simple_model()."
    out = {}
    for variable, found in many_small(srmi, categories, models):
        message = (
            f"Many small categories: {'; '.join(f'{name} ({how_many})' for name, how_many in found.items())}. A model "
            "can mistake chance differences between them for real ones. Where they matter, use group_levels= instead "
            f"(SRMI(auto_group_categoricals=True) does that for you). Otherwise, leave them out: {leave_out}"
        )
        #   (one variable can be imputed in a few steps)
        out.setdefault(variable.impute_var, dict(variable=variable.impute_var, predictors=list(found), message=message))
    return list(out.values())


def others_not_asked(srmi, predictors_of, universes: dict) -> list[dict]:
    """
    A yes/no's model has the partner's (or household's) answers to it. If they
    weren't asked, theirs is 0, like a "no". That matters if people's own
    answers differ between the two, and nothing in the model says who was asked.
    variable, predictors and message, for each variable where it does.
    """
    ASKED, UNKNOWN = "___others_asked___", "___others_unknown___"
    df = nw.from_native(srmi.df).lazy().collect().to_native()
    out = {}
    for variable in srmi.variables:
        name, where = variable.impute_var, variable.sample.Where
        if name.startswith("___") or name in out or where is None or df.schema.get(name) != pl.Boolean:
            continue
        predictors = [p for p in predictors_of(variable) if p in df.columns]
        asked_of = next((u for u in (universes.get(name), variable.parent) if isinstance(u, str)), "___")
        columns, options, rates = [], [], []
        #   (the partner first)
        for key, group in sorted(srmi.groups.items(), key=lambda g: g[0] != "couple"):
            others = group.others_name(key, name)
            #   (or it's already there: with other conditions too, no one column says who was asked)
            if not group.automatic or others not in predictors or group.others_name(key, asked_of) in predictors:
                continue
            rows = apply_expr(df, "with_columns", where.alias(ASKED)).with_columns(
                (pl.col(ASKED).is_null() | (pl.col(ASKED) & pl.col(name).is_null())).alias(UNKNOWN)
            )
            rows = with_others(rows, group, key, [ASKED, UNKNOWN])
            #   Asked and answered, with others who didn't say yes
            rows = rows.filter(
                pl.col(ASKED), pl.col(name).is_not_null(), pl.col(group.n_name(key)) > 0, pl.col(others) == 0,
                pl.col(group.others_name(key, UNKNOWN)) == 0,
            )  # fmt: skip
            asked = rows[group.others_name(key, ASKED)] > 0
            said_no, not_asked = rows.filter(asked)[name], rows.filter(~asked)[name]
            if min(said_no.len(), not_asked.len()) < MIN_ROWS or not _differ(said_no, not_asked):
                continue
            if any(_tells_apart(rows[p], asked) for p in predictors if p != others):
                continue
            columns.append(others)
            options.append("partner_variables" if key == "couple" else "household_variables")
            who = "the partner" if key == "couple" else "the rest of the household"
            rates.append(f"{said_no.mean():.0%} if {who} is a no, and {not_asked.mean():.0%} if outside the universe")
        if columns:
            fix = " and ".join(f'{option}=["{asked_of}"]' for option in options)
            if asked_of.startswith("___"):
                fix = "a yes/no for being in the universe, in " + " and ".join(f"{option}=" for option in options)
            message = (
                f"The model for {name} can't tell a no from being outside its universe ({' and '.join(columns)}: 0 for "
                f"both), and it matters. Share with a yes: {'; '.join(rates)}. To tell them apart, add {fix}."
            )
            out[name] = dict(variable=name, predictors=columns, message=message)
    return list(out.values())


def _differ(a: pl.Series, b: pl.Series) -> bool:
    """Whether two shares of yes are at least DIFFERENT apart, and not by chance."""
    variance = sum(x.mean() * (1 - x.mean()) / x.len() for x in (a, b))
    return abs(a.mean() - b.mean()) - 1.645 * variance**0.5 >= DIFFERENT


def _tells_apart(predictor: pl.Series, yes: pl.Series) -> bool:
    """One value of the predictor separates the two groups, like 0 (or an age) does."""
    if not (predictor.dtype.is_numeric() or predictor.dtype == pl.Boolean) or predictor.null_count():
        return False
    predictor = predictor.cast(pl.Float64)
    a, b = predictor.filter(yes), predictor.filter(~yes)
    return a.min() > b.max() or a.max() < b.min()


def by_message(records: list[dict]) -> dict[str, list[str]]:
    """The variables that have the same message."""
    out = {}
    for record in records:
        out.setdefault(record["message"], []).append(record["variable"])
    return out


def _target(y: pl.Series) -> tuple[np.ndarray | None, bool]:
    """What to predict, and whether it's 0/1. None: too few, or all the same."""
    if y.len() < MIN_ROWS or y.n_unique() < 2:
        return None, False
    binary = not y.dtype.is_numeric() or y.n_unique() == 2
    out = (y == _most_common(y)).to_numpy().astype(float)
    if (1 - out).sum() < MIN_CLASS or (binary and out.sum() < MIN_CLASS):
        return None, binary
    return (out if binary else (y.rank("average") / y.len()).to_numpy()), binary


def _most_common(y: pl.Series):
    return y.value_counts().sort("count", y.name, descending=True)[y.name][0]


def _model(x: pl.DataFrame, y: np.ndarray, binary: bool, threads: int) -> tuple[float, float, dict[str, float]]:
    """
    How well x predicts y on rows the model wasn't fit on, the low end of that
    (the same for an R2), and each column's share of the importance.
    """
    categories = [c for c, d in x.schema.items() if not (d.is_numeric() or d == pl.Boolean or d.is_temporal())]
    #   Missing is a value too: a follow-up can be null for a "no", not 0
    values = x.select(
        pl.col(c).cast(pl.String).rank("dense").cast(pl.Float64) if c in categories
        else pl.col(c).to_physical().cast(pl.Float64)
        for c in x.columns
    ).to_numpy()  # fmt: skip
    #   (the rows are already in random order)
    half = len(y) // 2
    data = lgb.Dataset(values[:half], y[:half], categorical_feature=[x.columns.index(c) for c in categories])
    parameters = {**PARAMETERS, "objective": "binary" if binary else "regression", "num_threads": threads}
    model = lgb.train(parameters, data, num_boost_round=ROUNDS)
    predicted, y = model.predict(values[half:]), y[half:]
    if binary:
        score = roc_auc_score(y, predicted) if 0 < y.sum() < len(y) else 0.0
        low = score - 1.645 * _auc_se(score, y.sum(), (1 - y).sum())
    else:
        score = 1 - ((y - predicted) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        low = score
    gain = model.feature_importance("gain")
    return float(score), float(low), dict(zip(x.columns, (gain / max(gain.sum(), 1e-12)).tolist()))


def _auc_se(auc: float, n_1: float, n_0: float) -> float:
    """Hanley and McNeil (1982)."""
    if min(n_1, n_0) == 0:
        return 0.0
    q_1, q_2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    variance = auc * (1 - auc) + (n_1 - 1) * (q_1 - auc**2) + (n_0 - 1) * (q_2 - auc**2)
    return float(np.sqrt(max(variance, 0) / (n_1 * n_0)))


def _follow_up(variable: pl.Series, predictor: pl.Series) -> bool:
    """The variable is a y/n, and the predictor is 0 or missing for every "no" but not every "yes"."""
    if variable.dtype != pl.Boolean or not (predictor.dtype.is_numeric() or predictor.dtype == pl.Boolean):
        return False
    some = predictor.cast(pl.Float64).fill_null(0.0) != 0
    no = ~variable
    if some.filter(no).any():
        return False
    #   Not by chance: enough of them, and some would have been a "no" if the two were unrelated
    n_some = int(some.sum())
    return n_some >= MIN_CLASS and (variable.mean() ** n_some) < 0.001
