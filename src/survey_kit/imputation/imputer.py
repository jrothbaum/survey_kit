"""
SRMI.Imputer: a model you write yourself. What SRMI needs to check it, call it,
and check what it returns.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import dill
import narwhals as nw
import numpy as np
import polars as pl

from .. import logger
from ..utilities.random import RandomNumberGenerator, generate_seed


@dataclass
class Predictions:
    """
    What an Imputer's predict() returns when SRMI should do the drawing.

    values : polars Series or one-dimensional numpy array
        The expected value for each row of X, in the same order. For a
        True/False variable, the probability.
    """

    values: pl.Series | np.ndarray


@dataclass
class Draws:
    """
    What an Imputer's predict() returns when it has done the drawing.

    values : polars Series or one-dimensional numpy array
        The imputed value for each row of X, in the same order.
    """

    values: pl.Series | np.ndarray


class Imputer:
    """
    A model of your own, to use as modeltype= in SRMI.add() and the rest.

    Subclass it with a fit() and a predict(), and say in `returns` how far your
    model goes. SRMI does the rest from there:

    - SRMI.Imputer.Predictions: the expected value for each row. SRMI matches each
      person who didn't answer to people with similar predictions, as it does for
      its own models. For numbers and True/False variables only.
    - SRMI.Imputer.Draws: the imputed values, of any type. SRMI uses them as they
      are. There's no matching, so parameters= doesn't apply.

    SRMI also handles who to fit to and impute, the predictors (including the
    household's and partner's), the weights, seeds and saving.

    Methods
    -------
    fit(X, y, weight, seed)
        X is a polars DataFrame of the predictors, with a row for each person
        who answered. y (their answers) and weight are polars Series. seed is an
        integer. Keep what you estimate on self. Every fit is on a new copy of
        your object, so nothing carries over from the last one.
    predict(X, seed)
        X is a polars DataFrame with the same columns. Returns what you said in
        `returns`: Predictions(values) or Draws(values), with a polars Series or
        one-dimensional numpy array that has one value for each row of X, in the
        same order. For a True/False variable, a prediction is the probability.

    With group_levels=, SRMI adds each group's effect to your predictions. y is
    then the answers less their group's effect, so it's numbers that can be
    negative, for a True/False variable too. Use a model for numbers.

    Text columns in X are polars Enums, with the same categories every time. X can
    have missing values, if the predictors do, and columns that are constant or
    repeat each other.

    Attributes
    ----------
    returns : type
        SRMI.Imputer.Predictions or SRMI.Imputer.Draws: which one predict()
        returns. Required.
    draws_parameters : bool
        Set to True if fit() draws the model's parameters (as a Bayesian model
        does), rather than estimating the best ones. By default False: SRMI
        reweights people at random before each fit, so the implicates differ by
        how uncertain the parameters are. With True, weight is the survey weight.
        Setting it when it isn't so makes confidence intervals too narrow.
    uses_weight : bool
        Set to False if fit() can't use weights. SRMI then repeats (and drops)
        rows in proportion to their weights. By default True.

    Examples
    --------
    >>> class Trees(SRMI.Imputer):
    ...     returns = SRMI.Imputer.Predictions
    ...
    ...     def __init__(self, trees=200):
    ...         self.trees = trees
    ...
    ...     def fit(self, X, y, weight, seed):
    ...         self.model = ExtraTreesRegressor(self.trees, random_state=seed)
    ...         self.model.fit(X.to_numpy(), y.to_numpy(), sample_weight=weight.to_numpy())
    ...
    ...     def predict(self, X, seed):
    ...         return SRMI.Imputer.Predictions(self.model.predict(X.to_numpy()))
    >>> srmi.add("hours", universe="worked", modeltype=Trees(trees=500))
    """

    Predictions = Predictions
    Draws = Draws

    returns = None
    draws_parameters = False
    uses_weight = True
    #   For logs and tables, as for Variable.ModelType
    name = "Imputer"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.name = cls.__name__

    def fit(self, X, y, weight, seed):
        raise NotImplementedError

    def predict(self, X, seed):
        raise NotImplementedError


def draws(modeltype) -> bool:
    """Whether it's an Imputer that makes its own draws."""
    return isinstance(modeltype, Imputer) and modeltype.returns is Draws


def _fail(message: str, error=ValueError) -> None:
    logger.error(message)
    raise error(message)


def check(modeltype, impute_var: str) -> None:
    """When a variable is made: is this Imputer (if it is one) complete, and can it be saved?"""
    if isinstance(modeltype, type) and issubclass(modeltype, Imputer):
        name = modeltype.__name__
        _fail(f"{impute_var}: modeltype= needs {name}(), with parentheses, not {name}")
    if not isinstance(modeltype, Imputer):
        return
    name = modeltype.name
    for method in ("fit", "predict"):
        if getattr(type(modeltype), method) is getattr(Imputer, method):
            _fail(f"{impute_var}: {name} needs a {method}() method")
    if modeltype.returns not in (Predictions, Draws):
        _fail(
            f"{impute_var}: {name} needs returns = SRMI.Imputer.Predictions or "
            "SRMI.Imputer.Draws, to say what predict() returns"
        )
    try:
        dill.dumps(modeltype, recurse=True)
    except Exception as e:
        _fail(
            f"{impute_var}: {name} can't be saved, which SRMI needs for running in parallel "
            f"and resuming ({e}). Create what can't be saved in fit() instead of __init__()"
        )


def check_settings(modeltype, impute_var: str, parameters: dict, dtype) -> None:
    """When a variable is added: do its settings and type go with this Imputer?"""
    from .parameters import Parameters

    name = modeltype.name
    if draws(modeltype):
        if parameters:
            _fail(
                f"{impute_var}: {name} makes its own draws, so parameters= (error=, the matching "
                "settings, donate_list=) doesn't apply. Remove it"
            )
        return
    if "estimator" not in parameters:
        _fail(f"{impute_var}: with {name}, parameters= has to be Parameters.Imputer(...)")
    if dtype is not None and dtype != nw.Boolean and not dtype.is_numeric():
        _fail(
            f"{impute_var} is {dtype}: predictions are for numbers and True/False variables. "
            "This one needs a model that returns Draws"
        )
    error = parameters["error"]
    if error == Parameters.ErrorDraw.leaf:
        _fail(f"{impute_var}: error=leaf isn't available for {name}")
    if error == Parameters.ErrorDraw.Random and dtype == nw.Boolean:
        _fail(
            f"{impute_var}: error=Random isn't available for {name} with a True/False variable. "
            "Use error=pmm"
        )


def fitted(imputer: Imputer, X: pl.DataFrame, y: pl.Series, weight: pl.Series | None) -> Imputer:
    """A copy of the imputer, fit to these rows."""
    imputer = deepcopy(imputer)
    if weight is None:
        weight = pl.Series("weight", np.ones(len(y)))
    if not imputer.uses_weight:
        rows = _rows_by_weight(weight.to_numpy())
        X, y, weight = X[rows], y[rows], pl.Series(weight.name, np.ones(len(rows)))
    #   (31 bits: what every library accepts)
    imputer.fit(X, y, weight, generate_seed(31))
    return imputer


def _rows_by_weight(weight: np.ndarray) -> np.ndarray:
    """
    As many row numbers as there are weights, each repeated in proportion to its
    weight: rounded up or down at random, by equally spaced points along the
    cumulative weights. (Independent draws would add their own variation to the
    bootstrap's, which is already in the weights.)
    """
    cumulative = np.cumsum(weight, dtype=float)
    n = len(weight)
    points = (np.arange(n) + RandomNumberGenerator().uniform()) * cumulative[-1] / n
    return np.minimum(np.searchsorted(cumulative, points, side="right"), n - 1)


def predicted(model: Imputer, X: pl.DataFrame, impute_var: str, dtype=None) -> pl.Series:
    """What the fitted model's predict() returns, or an error that says what's wrong with it."""
    where = f"{impute_var}: {model.name}.predict()"
    returned = model.predict(X, generate_seed(31))
    if not isinstance(returned, model.returns):
        _fail(f"{where} has to return {model.returns.__name__}(values), not {type(returned).__name__}")
    returned = returned.values
    if isinstance(returned, np.ndarray) and returned.ndim == 1:
        returned = pl.Series(returned.tolist() if returned.dtype == object else returned)
    if not isinstance(returned, pl.Series):
        got = f"shape {returned.shape}" if isinstance(returned, np.ndarray) else type(returned).__name__
        _fail(f"{where} needs values that are a polars Series or a one-dimensional numpy array, not {got}")
    if len(returned) != X.height:
        _fail(f"{where} returned {len(returned):,} values for {X.height:,} rows")
    bad = returned.null_count()
    if returned.dtype.is_float():
        bad += int((~returned.is_finite()).sum())
    if bad:
        _fail(f"{where} returned {bad:,} missing or infinite values")
    returned = returned.alias(impute_var)

    number = returned.dtype.is_numeric() or returned.dtype == pl.Boolean
    if not draws(model) or dtype.is_numeric():
        if not number:
            _fail(f"{where} has to return numbers, not {returned.dtype}")
        return returned.cast(pl.Float64) if returned.dtype == pl.Boolean else returned
    if dtype == pl.Boolean:
        if not number or not returned.cast(pl.Float64).is_in([0.0, 1.0]).all():
            _fail(f"{where} has to return True or False (or 1 and 0)")
        return returned.cast(pl.Float64) == 1
    if number:
        _fail(f"{where} has to return values of the variable, which is {dtype}, not {returned.dtype}")
    return returned.cast(pl.String)


class Estimator:
    """An Imputer that returns predictions, as the scikit-learn-style estimator Impute.regression() uses."""

    def __init__(self, imputer: Imputer, impute_var: str, grouped: bool = False):
        self.imputer = imputer
        self.impute_var = impute_var
        self.grouped = grouped

    def fit(self, X, y, sample_weight=None):
        weight = None if sample_weight is None else pl.Series("weight", sample_weight)
        try:
            self.fitted = fitted(self.imputer, X, y, weight)
        except Exception as e:
            if self.grouped:
                #   (such as a classifier's, or a log's)
                logger.error(
                    f"{self.impute_var}: {self.imputer.name}.fit() failed. With group_levels=, y is the answers less "
                    "their group's effect: numbers that can be negative, for a True/False variable too"
                )
            raise e
        return self

    def predict(self, X):
        return predicted(self.fitted, X, self.impute_var).to_numpy()


def fixed_categories(df) -> callable:
    """A function that makes frames' text columns Enums, with every category in df."""
    df = nw.from_native(df).lazy()
    text = [c for c, dtype in df.collect_schema().items() if dtype in (nw.String, nw.Categorical, nw.Enum)]
    categories = {}

    def convert(*frames: pl.DataFrame) -> list[pl.DataFrame]:
        for name in text:
            if name in frames[0].columns and name not in categories:
                found = df.select(nw.col(name).cast(nw.String)).unique().collect()[name].drop_nulls()
                categories[name] = pl.Enum(sorted(found.to_list()))
        casts = [pl.col(c).cast(pl.String).cast(e) for c, e in categories.items() if c in frames[0].columns]
        return [frame.with_columns(casts) for frame in frames]

    return convert
