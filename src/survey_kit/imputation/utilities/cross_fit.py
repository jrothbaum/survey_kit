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


class CrossFit:
    def __init__(self, cv_folds: int, n_model: int, df_impute, index: list[str]):
        """
        cv_folds folds for n_model donors; df_impute's recipients (identified
        by index) are each assigned one fold model at random.
        """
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
