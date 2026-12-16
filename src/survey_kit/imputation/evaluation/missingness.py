"""
Missingness mechanisms for imputation evaluation - impose known
nonresponse on complete data, so imputed results can be scored against
the values that were deleted (the role mice's ampute() plays in R).

Every mechanism here is one logistic model,

    P(missing_i) = expit(a + strength * z_i),

where z is a caller-supplied score expression standardized to mean 0 /
sd 1 over the data it's applied to, and the intercept a is solved so the
EXPECTED missing share equals `rate` exactly. Standardizing makes
`strength` comparable across scores: it is the sd of the logit index, so
strength=1 means a 1-sd move in the score multiplies the odds of
nonresponse by e (~2.7); strength=0 is MCAR at the same rate.

MAR vs MNAR is not a property of the score expression - it's a property
of the score relative to the IMPUTATION MODEL: a score built only from
variables the imputation model conditions on is MAR; one using the
imputed variable itself (self-masking) or a variable held out of the
model is MNAR. The constructors below exist to label results, not to
change the math; `kind` is carried into scoring output.
"""

from __future__ import annotations

from enum import Enum

import narwhals as nw
import numpy as np
import polars as pl
from narwhals.typing import IntoFrameT
from scipy.optimize import brentq
from scipy.special import expit

from ...utilities.dataframe import NarwhalsType
from ...utilities.random import RandomNumberGenerator, set_seed


class Missingness:
    """
    A logistic missingness mechanism with a target missing rate.

    Parameters
    ----------
    rate : float
        Expected share of rows set missing, in (0, 1).
    score : nw.Expr | pl.Expr | None, optional
        Expression evaluated on the complete data giving each row's
        propensity index (higher = more likely missing). Standardized
        before use, so only its shape matters - not its scale. Any
        expression works: nonlinear terms, interactions, indicators, or
        the to-be-imputed variable itself (self-masking). None (or
        strength=0) is MCAR. By default None.
    strength : float, optional
        Sd of the logit index (see module docstring). Negative reverses
        the direction. By default 1.0.
    kind : Missingness.Kind, optional
        Label for results tables - the caller's statement of how the
        score relates to the imputation model. By default inferred:
        MCAR when score is None or strength is 0, else MAR.
    name : str, optional
        Short label for results tables, by default "" (uses kind).

    Examples
    --------
    >>> import narwhals as nw
    >>> from survey_kit.imputation.evaluation import Missingness
    >>> mcar = Missingness.MCAR(rate=0.3)
    >>> #   U-shaped in age, steeper for women - MAR if the imputation
    >>> #       model includes age and sex (and is flexible enough)
    >>> mar = Missingness.MAR(
    ...     rate=0.3,
    ...     score=(nw.col("age") - 45) ** 2 + 400 * nw.col("female"),
    ...     strength=1.0,
    ... )
    >>> #   Self-masking: higher earners more likely to refuse
    >>> mnar = Missingness.MNAR(rate=0.3, score=nw.col("earn").rank())
    >>> df_missing, mask = mar.apply(df, columns=["earn"], seed=123)
    """

    class Kind(Enum):
        MCAR = "MCAR"
        MAR = "MAR"
        MNAR = "MNAR"

    def __init__(
        self,
        rate: float,
        score: nw.Expr | pl.Expr | None = None,
        strength: float = 1.0,
        kind: Missingness.Kind | None = None,
        name: str = "",
    ):
        if not 0 < rate < 1:
            raise ValueError(f"rate must be in (0, 1), got {rate}")
        if score is not None and not isinstance(score, (nw.Expr, pl.Expr)):
            raise TypeError(
                f"score must be a narwhals or polars expression, got {type(score)}"
            )

        self.rate = rate
        self.score = score
        self.strength = strength
        if kind is None:
            kind = (
                Missingness.Kind.MCAR
                if (score is None or strength == 0)
                else Missingness.Kind.MAR
            )
        self.kind = kind
        self.name = name if name != "" else kind.value

    @classmethod
    def MCAR(cls, rate: float, name: str = "") -> Missingness:
        """Missing completely at random - a Bernoulli(rate) draw per row."""
        return cls(rate=rate, score=None, kind=cls.Kind.MCAR, name=name)

    @classmethod
    def MAR(
        cls,
        rate: float,
        score: nw.Expr | pl.Expr,
        strength: float = 1.0,
        name: str = "",
    ) -> Missingness:
        """
        Missing at random - the score must use only variables the
        imputation model conditions on (in a form the model can
        represent, or the mechanism is MAR in principle but the model is
        misspecified for it - which is itself worth testing).
        """
        return cls(rate=rate, score=score, strength=strength, kind=cls.Kind.MAR, name=name)

    @classmethod
    def MNAR(
        cls,
        rate: float,
        score: nw.Expr | pl.Expr,
        strength: float = 1.0,
        name: str = "",
    ) -> Missingness:
        """
        Missing not at random - the score uses the imputed variable
        itself (self-masking) or variables held out of the imputation
        model. No imputation model is expected to remove the resulting
        bias; evaluating it measures how much bias each model leaves.
        """
        return cls(rate=rate, score=score, strength=strength, kind=cls.Kind.MNAR, name=name)

    def __repr__(self) -> str:
        return (
            f"Missingness(name={self.name!r}, kind={self.kind.value}, "
            f"rate={self.rate}, strength={self.strength})"
        )

    def standardized_score(self, df: IntoFrameT) -> np.ndarray:
        """
        The score expression evaluated on df, standardized to mean 0 /
        sd 1. All zeros for MCAR or a constant score.
        """
        nw_type = NarwhalsType(df)
        if self.score is None or self.strength == 0:
            n = nw_type.safe_to_narwhals().select(nw.len()).collect().item()
            return np.zeros(n)

        if isinstance(self.score, pl.Expr):
            values = (
                nw_type.to_polars()
                .lazy()
                .select(self.score.cast(pl.Float64).alias("score"))
                .collect()["score"]
                .to_numpy()
            )
        else:
            values = (
                nw_type.safe_to_narwhals()
                .select(self.score.cast(nw.Float64).alias("score"))
                .collect()["score"]
                .to_numpy()
            )

        if np.isnan(values).any():
            raise ValueError(
                f"{self!r}: score has {int(np.isnan(values).sum())} null/NaN "
                "values - missingness is imposed on complete data, so every "
                "variable in the score must be observed"
            )

        sd = values.std()
        if sd == 0:
            return np.zeros(len(values))
        return (values - values.mean()) / sd

    def probabilities(self, df: IntoFrameT) -> np.ndarray:
        """
        Each row's probability of being set missing, with the intercept
        solved so the probabilities average exactly to `rate`.
        """
        z = self.standardized_score(df) * self.strength
        if not z.any():
            return np.full(len(z), self.rate)

        #   mean(expit(a + z)) is strictly increasing in a, from 0 to 1 -
        #       any bracket wide enough to cover the range of z holds the
        #       single root.
        bound = np.abs(z).max() + abs(np.log(self.rate / (1 - self.rate))) + 10
        a = brentq(lambda a: expit(a + z).mean() - self.rate, -bound, bound)
        return expit(a + z)

    def draw(self, df: IntoFrameT, seed: int = 0) -> np.ndarray:
        """
        One Bernoulli draw per row from probabilities(df) - True means
        the row is set missing.

        Parameters
        ----------
        df : IntoFrameT
            Complete data.
        seed : int, optional
            Random seed, by default 0 (survey_kit's random stream, which
            set_seed() makes reproducible).
        """
        p = self.probabilities(df)
        if seed > 0:
            set_seed(seed)
        rng = RandomNumberGenerator()
        return rng.random(len(p)) < p

    def apply(
        self,
        df: IntoFrameT,
        columns: str | list[str],
        seed: int = 0,
        mask: np.ndarray | None = None,
    ) -> tuple[IntoFrameT, np.ndarray]:
        """
        Set `columns` to null on the rows a draw selects.

        All columns are set missing on the SAME rows (unit-level
        nonresponse for that set of items). Call apply() once per
        mechanism for item-specific patterns.

        Parameters
        ----------
        df : IntoFrameT
            Complete data.
        columns : str | list[str]
            Columns to set missing.
        seed : int, optional
            Random seed for the draw, by default 0.
        mask : np.ndarray | None, optional
            A precomputed boolean mask (e.g. from draw()) to apply
            instead of drawing a new one. By default None.

        Returns
        -------
        tuple[IntoFrameT, np.ndarray]
            df (same backend as passed) with `columns` nulled on the
            masked rows, and the boolean mask (True = set missing).
        """
        if isinstance(columns, str):
            columns = [columns]
        if mask is None:
            mask = self.draw(df, seed=seed)

        nw_type = NarwhalsType(df)
        df_pl = nw_type.to_polars().lazy().collect()
        if len(mask) != df_pl.height:
            raise ValueError(
                f"mask has {len(mask)} rows, df has {df_pl.height}"
            )

        missing_col = "___missingness_mask___"
        df_pl = (
            df_pl.with_columns(pl.Series(missing_col, mask, dtype=pl.Boolean))
            .with_columns(
                [
                    pl.when(pl.col(missing_col))
                    .then(None)
                    .otherwise(pl.col(coli))
                    .alias(coli)
                    for coli in columns
                ]
            )
            .drop(missing_col)
        )

        #   nw_type.df is the native frame - keep a polars input's laziness
        if isinstance(nw_type.df, pl.LazyFrame):
            df_pl = df_pl.lazy()
        df_out = nw_type.from_polars(df_pl)
        if nw_type.is_narwhals:
            df_out = nw.from_native(df_out)
        return df_out, mask
