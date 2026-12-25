"""
Cross-fitted predictions for predictive mean matching (cv_folds - see
Parameters._tabular_ml_params).

Donors are split into cv_folds random folds and one model is fit without
each fold. Each donor is predicted by the model that didn't see it, and
each recipient by one fold model drawn at random, so both sides are
predicted by the same kind of model (fit on (cv_folds - 1) / cv_folds of
the donors) and no model is fit on all of them.
"""

from __future__ import annotations

from typing import Any, Callable

import narwhals as nw
import numpy as np
import polars as pl

from ...utilities.random import RandomNumberGenerator

_FOLD = "___cross_fit_fold___"

#   cv_folds="auto": 3 folds from this many informative donors, else 5
AUTO_FOLDS_MIN_DONORS = 5000


def fold_count(cv_folds: int | str, df_model, y: str) -> int:
    """
    The number of folds: cv_folds, or for "auto", 3 when the donors have at
    least AUTO_FOLDS_MIN_DONORS informative values, otherwise 5 - so a small
    model's fold models train on 80% of its donors rather than 67%.
    """
    if cv_folds != "auto":
        return cv_folds
    return 3 if informative_donors(df_model, y) >= AUTO_FOLDS_MIN_DONORS else 5


def informative_donors(df_model, y: str) -> int:
    """Donors with information about y: nonzero values; for a y/n, the rarer answer."""
    lf = nw.from_native(df_model).lazy()
    dtype = lf.collect_schema()[y]
    if not (dtype == nw.Boolean or dtype.is_numeric()):
        #   (labels: every donor counts)
        informative = lf.select(nw.len()).collect().item()
    else:
        value = nw.col(y).cast(nw.Float64)
        n, nonzero, binary = (
            lf.select(
                nw.len().alias("n"),
                (value != 0).sum().alias("nonzero"),
                value.is_in([0.0, 1.0]).all().alias("binary"),
            )
            .collect()
            .row(0)
        )
        informative = min(nonzero, n - nonzero) if binary else nonzero
    return informative


class CrossFit:
    def __init__(
        self, cv_folds: int, n_model: int, df_impute, index: list[str], same_folds: CrossFit | None = None
    ):
        """
        cv_folds folds for n_model donors; df_impute's recipients (identified
        by index) are each assigned one fold model at random. same_folds:
        another model's CrossFit on the same rows, to split them its way.
        """
        if same_folds is not None:
            self.__dict__.update(same_folds.__dict__)
            self.models = []
            return
        rng = RandomNumberGenerator()
        self.cv_folds = cv_folds
        self.index = index
        self.folds_model = rng.integers(0, cv_folds, size=n_model)
        df_folds = nw.from_native(df_impute).lazy().select(index).collect().to_polars()
        self.folds_impute = rng.integers(0, cv_folds, size=df_folds.height)
        self.df_folds_impute = df_folds.with_columns(pl.Series(_FOLD, self.folds_impute))
        self.models: list[Any] = []

    def fit(
        self,
        fit_fold: Callable[[np.ndarray], Any],
        predict_model: Callable[[Any, np.ndarray], np.ndarray],
        predict_impute: Callable[[Any, np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        fit_fold(train_mask) -> a model fit on those donors;
        predict_model / predict_impute(model, mask) -> its predictions for
        those donors / recipients. Returns (donor, recipient) predictions,
        in row order, and keeps the models for predict_rows.
        """
        p_model = np.empty(len(self.folds_model), dtype=float)
        p_impute = np.empty(len(self.folds_impute), dtype=float)
        for foldi in range(self.cv_folds):
            holdout = self.folds_model == foldi
            model = fit_fold(~holdout)
            #   (with very few donors, a fold can be empty)
            if holdout.any():
                p_model[holdout] = predict_model(model, holdout)
            assigned = self.folds_impute == foldi
            if assigned.any():
                p_impute[assigned] = predict_impute(model, assigned)
            self.models.append(model)
        return p_model, p_impute

    def predict_rows(
        self, rows, predict: Callable[[Any, pl.DataFrame], np.ndarray]
    ) -> np.ndarray:
        """
        Recipient rows again (e.g. a later within-unit round), each by its
        own fold model: predict(model, rows) -> predictions, in rows' order.
        """
        rows = nw.from_native(rows).lazy().collect().to_polars()
        folds = (
            rows.select(self.index)
            .join(self.df_folds_impute, on=self.index, how="left", maintain_order="left")
            .get_column(_FOLD)
            .to_numpy()
        )
        out = np.empty(rows.height, dtype=float)
        for foldi, model in enumerate(self.models):
            assigned = folds == foldi
            if assigned.any():
                out[assigned] = predict(model, rows.filter(pl.Series(assigned)))
        return out
