from __future__ import annotations
import numpy as np
import random
import polars as pl
from datetime import date, datetime

from .compress import compress_df
from .. import logger


def set_seed(seed: int = 0):
    """
    Set the random seed for reproducibility.

    Sets the seed for Python's random module, which is used by the
    random number generator in this module.

    Parameters
    ----------
    seed : int, optional
        Random seed. If 0 or less, does not set seed. Default is 0.

    Examples
    --------
    >>> from survey_kit.utilities.random import set_seed, generate_seed
    >>> set_seed(12345)
    >>> seed1 = generate_seed()
    >>> set_seed(12345)
    >>> seed2 = generate_seed()
    >>> assert seed1 == seed2  # Same seed produces same sequence
    """

    if seed > 0:
        random.seed(seed)


def get_random_state():
    """
    Get the current state of the random number generator.

    Returns
    -------
    tuple
        Internal state of Python's random module.

    Examples
    --------
    >>> from survey_kit.utilities.random import get_random_state, set_random_state
    >>> state = get_random_state()
    >>> # ... do some random operations ...
    >>> set_random_state(state)  # Restore to previous state
    """
    return random.getstate()


def set_random_state(value):
    """
    Set the random number generator to a specific state.

    Parameters
    ----------
    value : tuple
        State tuple from get_random_state().

    Examples
    --------
    >>> state = get_random_state()
    >>> # ... do some random operations ...
    >>> set_random_state(state)  # Restore to previous state
    """
    random.setstate(value)


def RandomNumberGenerator() -> np.random.Generator:
    """
    Create a new numpy random number generator with random seed.

    Returns
    -------
    np.random.Generator
        Numpy random number generator initialized with a random seed
        from Python's random module.

    Examples
    --------
    >>> from survey_kit.utilities.random import RandomNumberGenerator
    >>> rng = RandomNumberGenerator()
    >>> random_values = rng.normal(loc=0, scale=1, size=100)
    """
    return np.random.default_rng(random.randint(1, 2**63 - 1))


def generate_seed(power_of_2_limit: int = 32):
    """
    Generate a random seed value.

    Parameters
    ----------
    power_of_2_limit : int, optional
        Upper bound is 2^power_of_2_limit. Default is 32.

    Returns
    -------
    int
        Random integer from 1 to 2^power_of_2_limit - 2.

    Examples
    --------
    >>> from survey_kit.utilities.random import generate_seed, set_seed
    >>> seed = generate_seed()
    >>> set_seed(seed)  # Use for reproducibility
    """
    rng = RandomNumberGenerator()
    return int(rng.integers(1, 2**power_of_2_limit - 1, 1)[0])


#   TODO - convert this to an IO plugin so I can be lazy?
class RandomData:
    """
    Generate random data, in a slightly easier way.

    Parameters
    ----------
    n_rows : int
        Number of rows in the data to be generated
    seed : int, optional
        For replicability, set the seed.
        Default is 0 (which does not set the seed)

    Examples
    --------
    Create a dataframe with random variables:

    >>> nRows = 10000
    >>> df = (RandomData(n_rows=nRows, seed=89465551)
    ...       .index("index")
    ...       .integer("year", lower=2015, upper=2020)
    ...       .float("var1", 0, 100000)
    ...       .integer("var2", 1, 100000)
    ...       .integer("var3", 1, 50)
    ...       .float("var4", 0, 1)
    ...       .date("date", date(2020, 1, 1), date(2025, 12, 31))
    ...       .datetime("datetime", date(2020, 1, 1), date(2025, 12, 31))
    ...       .np_distribution("v_normal", "normal", loc=1, scale=2)
    ...       .np_distribution("v_lognormal", "lognormal", mean=1, sigma=2)
    ...       .to_df()
    ... )

    Data for an imputation tutorial: columns built from other columns, then
    missing values. The true values are kept, so to_df(missing=False) gives
    the complete data to compare against.

    >>> rd = (RandomData(n_rows=5_000, seed=20261221)
    ...       .index("id")
    ...       .integer("age", 18, 80)
    ...       .normal("x")
    ...       .with_columns(
    ...           employed=lambda df, rng: df["x"] + rng.normal(size=len(df)) > -0.3,
    ...       )
    ...       .missing("employed", 0.2)
    ... )
    >>> df, truth = rd.to_df(compress=False), rd.to_df(compress=False, missing=False)

    Households: one row per person, with a household id, a line number
    (1 is the householder) and the spouse's line number (0 for none), and
    household-level draws with by=:

    >>> df = (RandomData.households(n_households=5_000, seed=1)
    ...       .normal("hh_effect", by="hh_id")
    ...       .bernoulli("snap", 0.1, by="hh_id")
    ...       .missing("snap", 0.25, by="hh_id")   # missing for the whole household
    ...       .to_df(compress=False))
    """

    def __init__(self, n_rows: int, seed: int = 0):
        if seed > 0:
            set_seed(seed)

        self.rng = RandomNumberGenerator()
        self.n_rows = n_rows
        self._data = {}
        #   Missing-value masks by column, applied in to_df() so the true
        #       values stay available (to_df(missing=False))
        self._missing = {}

    @classmethod
    def households(
        cls,
        n_households: int,
        seed: int = 0,
        spouse_share: float = 0.6,
        others: tuple[int, int] = (0, 2),
        others_share: float = 1.0,
        hh_id: str = "hh_id",
        line: str = "line",
        spouse: str = "spouse",
    ) -> RandomData:
        """
        Start a dataset of people in households, one row per person.

        Each household has a householder (line 1), a spouse (line 2) with
        probability spouse_share, and then between others[0] and others[1]
        other members (with probability others_share; otherwise none).

        Parameters
        ----------
        n_households : int
            Number of households.
        seed : int, optional
            For replicability. Default is 0 (which does not set the seed).
        spouse_share : float, optional
            Share of households with a spouse. Default is 0.6.
        others : tuple[int, int], optional
            Fewest and most other members (inclusive). Default is (0, 2).
        others_share : float, optional
            Share of households that can have other members. Default is 1.0.
        hh_id, line, spouse : str, optional
            Column names for the household id (1, 2, ...), the line number
            and the spouse's line number (0 for no spouse).

        Returns
        -------
        RandomData
            With n_rows set to the number of people.

        Examples
        --------
        >>> rd = RandomData.households(n_households=4_000, seed=1, spouse_share=0.55)
        >>> groups = {"couple": SRMI.Group.pairs(unit="hh_id", line="line", pointer="spouse")}
        """
        if seed > 0:
            set_seed(seed)
        rng = RandomNumberGenerator()

        married = rng.random(n_households) < spouse_share
        n_others = rng.integers(others[0], others[1] + 1, size=n_households) * (
            rng.random(n_households) < others_share
        )
        size = 1 + married + n_others
        hh = np.repeat(np.arange(1, n_households + 1), size)
        lines = np.concatenate([np.arange(1, k + 1) for k in size])
        spouses = np.where(married[hh - 1] & (lines <= 2), 3 - lines, 0)

        obj = cls(n_rows=len(hh))
        obj.rng = rng
        obj._data[hh_id] = hh
        obj._data[line] = lines
        obj._data[spouse] = spouses
        return obj

    def _frame(self) -> pl.DataFrame:
        return pl.DataFrame(self._data)

    def _resolve(self, kwargs: dict) -> dict:
        """Evaluate any polars expression among a distribution's arguments
        on the columns so far, so a parameter can differ by row (e.g. a mean
        that depends on age)"""
        exprs = {k: v for k, v in kwargs.items() if isinstance(v, pl.Expr)}
        if not exprs:
            return kwargs
        df = self._frame().select(
            **{k: v.cast(pl.Float64) for k, v in exprs.items()}
        )
        return kwargs | {
            k: np.broadcast_to(df[k].to_numpy(), (self.n_rows,)) for k in exprs
        }

    def _draw(self, draw, by: str | None, row_parameters: bool = False):
        """draw(size) once per row, or once per unique value of by (shared
        by every row with that value)"""
        if by is not None and row_parameters:
            message = "by= can't be combined with a parameter that is an expression"
            logger.error(message)
            raise Exception(message)
        if by is None:
            return draw(self.n_rows)
        _, codes = np.unique(np.asarray(self._data[by]), return_inverse=True)
        return draw(int(codes.max()) + 1)[codes]

    def index(self, name: str) -> RandomData:
        """
        Create an index column (0 to n_rows - 1)

        Parameters
        ----------
        name : str
            column name

        Returns
        -------
        RandomData object (so you can chain calls)
        """
        self._data[name] = range(0, self.n_rows)

        return self

    def boolean(self, name: str) -> RandomData:
        """
        Create a True/False column, each equally likely (see bernoulli for
        another probability)

        Parameters
        ----------
        name : str
            column name

        Returns
        -------
        RandomData object (so you can chain calls)
        """

        self._data[name] = self.rng.uniform(low=-1, high=1, size=self.n_rows) > 0

        return self

    def integer(
        self, name: str, lower: int, upper: int, by: str | None = None
    ) -> RandomData:
        """
        Create an integer column in [lower,upper]

        Parameters
        ----------
        name : str
            column name
        lower : int
            lower bound (inclusive)
        upper : int
            upper bound (inclusive)
        by : str, optional
            Draw once per value of this column (e.g. a household id), so
            every row with that value gets the same draw.

        Returns
        -------
        RandomData object (so you can chain calls)
        """

        self._data[name] = self._draw(
            lambda k: np.ceil(self.rng.uniform(low=lower - 1, high=upper, size=k)),
            by,
        ).astype(np.int64)

        return self

    def float(
        self, name: str, lower: float, upper: float, by: str | None = None
    ) -> RandomData:
        """
        Create a float64 column in (lower,upper)

        Parameters
        ----------
        name : str
            column name
        lower : float
            lower bound
        upper : float
            upper bound
        by : str, optional
            Draw once per value of this column (see integer).

        Returns
        -------
        RandomData object (so you can chain calls)
        """

        self._data[name] = self._draw(
            lambda k: self.rng.uniform(low=lower, high=upper, size=k), by
        )

        return self

    def date(self, name: str, start: date, end: date) -> RandomData:
        """
        Create a date column in [start,end]

        Parameters
        ----------
        name : str
            column name
        start : date
            lower bound
        end : date
            upper bound

        Returns
        -------
        RandomData object (so you can chain calls)
        """
        dates = pl.date_range(start, end, "1d", eager=True)
        self._data[name] = dates.gather(self.rng.integers(len(dates), size=self.n_rows))

        return self

    def datetime(
        self, name: str, start: datetime | date, end: datetime | date
    ) -> RandomData:
        """
        Create a datetime column in [start,end], to the minute

        Parameters
        ----------
        name : str
            column name
        start : datetime | date
            lower bound
        end : datetime | date
            upper bound

        Returns
        -------
        RandomData object (so you can chain calls)
        """

        times = pl.datetime_range(start, end, "1m", eager=True)
        self._data[name] = times.gather(self.rng.integers(len(times), size=self.n_rows))

        return self

    def np_distribution(
        self, name: str, distribution: str, by: str | None = None, **kwargs
    ) -> RandomData:
        """
        Create a column from a numpy distribution.

        Parameters
        ----------
        name : str
            Column name.
        distribution : str
            Name of numpy random distribution (e.g., "normal", "lognormal", "exponential").
            Must be a valid method of np.random.Generator.
        by : str, optional
            Draw once per value of this column (see integer).
        **kwargs
            Keyword arguments passed to the distribution function (e.g., loc, scale for normal).
            A polars expression is evaluated on the columns so far, so a
            parameter can vary by row, e.g. sigma=0.3 + 0.3 * (pl.col("x") > 0).

        Returns
        -------
        RandomData
            Self for method chaining.

        Raises
        ------
        Exception
            If distribution is not a valid numpy random distribution.

        Examples
        --------
        >>> df = (RandomData(n_rows=1000, seed=123)
        ...       .np_distribution("normal_var", "normal", loc=0, scale=1)
        ...       .np_distribution("lognormal_var", "lognormal", mean=1, sigma=2)
        ...       .np_distribution("exponential_var", "exponential", scale=1.5)
        ...       .to_df())
        """

        if hasattr(self.rng, distribution):
            generator = getattr(self.rng, distribution)
            resolved = self._resolve(kwargs)
            self._data[name] = self._draw(
                lambda k: generator(size=k, **resolved),
                by,
                row_parameters=resolved is not kwargs,
            )
        else:
            message = f"Numpy generator does not have the function '{distribution}'"
            logger.error(message)
            raise Exception(message)

        return self

    def normal(
        self,
        name: str,
        mean: float | pl.Expr = 0.0,
        sd: float | pl.Expr = 1.0,
        by: str | None = None,
    ) -> RandomData:
        """
        Create a normally distributed column.

        Parameters
        ----------
        name : str
            Column name.
        mean, sd : float | pl.Expr, optional
            Mean and standard deviation. Default is 0 and 1. An expression
            is evaluated on the columns so far, which makes the column a
            regression on them:

            >>> rd.normal("income", mean=40_000 + 8_000 * pl.col("x"), sd=5_000)
        by : str, optional
            Draw once per value of this column (see integer).

        Returns
        -------
        RandomData
            Self for method chaining.
        """
        return self.np_distribution(name, "normal", by=by, loc=mean, scale=sd)

    def bernoulli(
        self, name: str, p: float | pl.Expr = 0.5, by: str | None = None
    ) -> RandomData:
        """
        Create a True/False column, True with probability p.

        Parameters
        ----------
        name : str
            Column name.
        p : float | pl.Expr, optional
            Probability of True. Default is 0.5. An expression is evaluated
            on the columns so far, e.g. 0.3 + 0.4 * (pl.col("age") > 60).
        by : str, optional
            Draw once per value of this column (see integer).

        Returns
        -------
        RandomData
            Self for method chaining.
        """
        resolved = self._resolve({"p": p})
        self._data[name] = self._draw(
            lambda k: self.rng.random(k) < resolved["p"],
            by,
            row_parameters=resolved["p"] is not p,
        )
        return self

    def choice(
        self,
        name: str,
        values: list,
        p: list[float] | None = None,
        by: str | None = None,
    ) -> RandomData:
        """
        Create a column of values drawn from a list (e.g. category labels).

        Parameters
        ----------
        name : str
            Column name.
        values : list
            The values to draw from.
        p : list[float], optional
            The probability of each value. Default is equal probabilities.
        by : str, optional
            Draw once per value of this column (see integer).

        Returns
        -------
        RandomData
            Self for method chaining.
        """
        self._data[name] = self._draw(
            lambda k: self.rng.choice(values, size=k, p=p), by
        )
        return self

    def with_columns(self, *exprs, **named_exprs) -> RandomData:
        """
        Add or replace columns built from the columns so far.

        Each argument is anything polars' with_columns takes. A named
        argument can also be a function f(df, rng) that returns an array
        or Series of length n_rows, for columns that need fresh noise:

        >>> rd.with_columns(
        ...     log_earnings=pl.col("earnings").log1p(),
        ...     hours=lambda df, rng: 40 + 5 * df["x"] + rng.normal(scale=6, size=len(df)),
        ... )

        Columns are added in order, so a later one can use an earlier one.

        Returns
        -------
        RandomData
            Self for method chaining.
        """
        df = self._frame()
        if exprs:
            df = df.with_columns(*exprs)
        for name, value in named_exprs.items():
            if callable(value):
                df = df.with_columns(pl.Series(name, value(df, self.rng)))
            else:
                df = df.with_columns(**{name: value})
        self._data = {c: df[c] for c in df.columns}
        return self

    def drop(self, *names: str) -> RandomData:
        """
        Drop columns (e.g. helper columns only used to build others).

        Returns
        -------
        RandomData
            Self for method chaining.
        """
        for name in names:
            self._data.pop(name)
            self._missing.pop(name, None)
        return self

    def missing(
        self,
        columns: str | list[str],
        share: float | pl.Expr = 0.2,
        where: pl.Expr | None = None,
        by: str | None = None,
        together: bool = False,
        follow: str | list[str] | None = None,
    ) -> RandomData:
        """
        Make values missing. The true values are kept: to_df() applies the
        missing values and to_df(missing=False) doesn't.

        Calls add up: a value is missing if any call made it missing.

        Parameters
        ----------
        columns : str | list[str]
            The columns to make missing.
        share : float | pl.Expr, optional
            The probability that a value is missing. An expression makes it
            depend on other columns (missing at random), e.g.
            0.1 + 0.2 * (pl.col("age") > 60). Default is 0.2.
        where : pl.Expr, optional
            Only rows where this is True can be missing (e.g. a question
            asked only of people 62 and over).
        by : str, optional
            One draw per value of this column, so a household item is
            missing for the whole household.
        together : bool, optional
            One draw for all the columns, so they are missing on the same
            rows (a skipped block of questions). Default is False
            (independent draws for each column).
        follow : str | list[str], optional
            Also make the columns missing wherever these columns are
            already missing, e.g. follow="worked" for questions asked only
            of people who worked. Set the followed column's missing values
            first.

        Returns
        -------
        RandomData
            Self for method chaining.

        Examples
        --------
        >>> (rd.missing("worked", 0.2)
        ...    .missing(["self_employed", "wages"], 0.1, follow="worked")
        ...    .missing("retirement", 0.2, where=pl.col("age") >= 62)
        ...    .missing("snap", 0.2, by="hh_id"))
        """
        columns = [columns] if isinstance(columns, str) else list(columns)
        follow = [follow] if isinstance(follow, str) else list(follow or [])

        df = self._frame()
        if not isinstance(share, pl.Expr):
            share = pl.lit(share)
        p = df.select(share.cast(pl.Float64).alias("p"))["p"]
        p = np.broadcast_to(p.to_numpy(), (self.n_rows,))
        if where is None:
            allowed = np.ones(self.n_rows, dtype=bool)
        else:
            allowed = df.select(where.fill_null(False).alias("w"))["w"].to_numpy()
            allowed = np.broadcast_to(allowed, (self.n_rows,))

        shared_draw = self._draw(self.rng.random, by) if together else None
        for column in columns:
            if column not in self._data:
                message = f"missing(): no column named '{column}'"
                logger.error(message)
                raise Exception(message)
            u = shared_draw if together else self._draw(self.rng.random, by)
            mask = (u < p) & allowed
            for f in follow:
                mask = mask | self._missing.get(f, np.zeros(self.n_rows, dtype=bool))
            self._missing[column] = (
                self._missing.get(column, np.zeros(self.n_rows, dtype=bool)) | mask
            )
        return self

    def to_df(self, compress: bool = True, missing: bool = True) -> pl.DataFrame:
        """
        Convert accumulated random data to a Polars DataFrame.

        Parameters
        ----------
        compress : bool, optional
            Apply compression to reduce memory usage by downcasting numeric types.
            Default is True. Note that compression also turns whole-number
            floats into integers and 0/1 columns into booleans.
        missing : bool, optional
            Apply the missing values set with missing(). Default is True;
            False gives the true, complete data.

        Returns
        -------
        pl.DataFrame
            DataFrame containing all generated columns.

        Examples
        --------
        >>> df = (RandomData(n_rows=1000, seed=123)
        ...       .integer("id", 1, 1000)
        ...       .float("value", 0, 100)
        ...       .to_df())
        >>> print(df)

        >>> # Without compression
        >>> df_uncompressed = (RandomData(n_rows=1000, seed=123)
        ...                    .integer("id", 1, 1000)
        ...                    .to_df(compress=False))
        """

        df = pl.DataFrame(self._data)
        if missing and self._missing:
            df = df.with_columns(
                pl.when(pl.Series(mask)).then(None).otherwise(pl.col(c)).alias(c)
                for c, mask in self._missing.items()
            )
        if compress:
            return compress_df(df)
        else:
            return df
