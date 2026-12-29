from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np

from ...utilities.inputs import create_folders_if_needed
from ...utilities.random import generate_seed, RandomNumberGenerator
from ... import logger


def load_tuned_params(path: str) -> dict | None:
    """
    Read back the settings that Tuner.run() saved (via path_save), without
    what the file says about how they were chosen - returns None if path is empty or nothing has been saved
    there yet (e.g. the very first run, before any tuning pass has
    completed). Used both by SRMI's own tune-before-run preprocessing (to
    check whether a fresh tuning pass is even needed) and by the actual
    per-iteration fit (to re-load the tuned values fresh from disk every
    time, rather than trying to carry a fitted-in-memory value across a
    deepcopy(variable) or a parallel worker process boundary).
    """
    if path == "" or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)["settings"]


@dataclass
class IntRange:
    """An integer hyperparameter, uniform (or log-uniform) between low/high."""

    low: int
    high: int
    log: bool = False

    def suggest(self, trial, name: str) -> int:
        return trial.suggest_int(name, self.low, self.high, log=self.log)


@dataclass
class FloatRange:
    """A float hyperparameter, uniform (or log-uniform) between low/high."""

    low: float
    high: float
    log: bool = False

    def suggest(self, trial, name: str) -> float:
        return trial.suggest_float(name, self.low, self.high, log=self.log)


@dataclass
class Categorical:
    """A hyperparameter chosen from a fixed set of values."""

    choices: list

    def suggest(self, trial, name: str):
        return trial.suggest_categorical(name, list(self.choices))


class HyperparameterSpace:
    """
    A named, typed hyperparameter search space - replaces a bare
    {"num_leaves": [2, 256]} dict with self-documenting IntRange/FloatRange/
    Categorical fields, e.g.:

        HyperparameterSpace(
            num_leaves=IntRange(2, 256),
            learning_rate=FloatRange(1e-3, 0.3, log=True),
            boosting=Categorical(["gbdt", "dart"]),
        )

    Extensible: any object with a `.suggest(trial, name)` method can be used
    as a field value - a new distribution type is just a new small class,
    not a change to HyperparameterSpace or Tuner.
    """

    def __init__(self, **fields):
        self.fields = fields

    def suggest(self, trial) -> dict:
        return {name: spec.suggest(trial, name) for name, spec in self.fields.items()}

    def __or__(self, other: "HyperparameterSpace") -> "HyperparameterSpace":
        """
        Combine two spaces - other's fields win on overlap. Lets a caller
        start from a preset default space and override/extend a few fields,
        e.g. `SomeDefaultSpace() | HyperparameterSpace(num_leaves=IntRange(2, 6))`.
        """
        return HyperparameterSpace(**{**self.fields, **other.fields})


class Objective(Enum):
    """
    What a LightGBM trial is scored on, instead of the model's own loss: see
    Tuner(objective=).
    """

    binary_accuracy = "binary_accuracy"
    #   Same Sum/Mean squared error (for a y/n, the Brier score)
    sse = "sse"
    mse = "mse"
    mae = "mae"


#   LightGBM's name for each, all of them lower for a better model
_METRICS = {
    Objective.binary_accuracy: "binary_error",
    Objective.sse: "l2",
    Objective.mse: "l2",
    Objective.mae: "l1",
}

#   Stop a trial once this many more trees haven't helped
_PATIENCE = 50


class Tuner:
    """
    One tuner class for every imputation model family - the same instance
    is meant to be reused across many Variables (e.g. via SRMI.Defaults),
    each getting its own independent search and its own result:

        tuner = Tuner(
            space=HyperparameterSpace(num_leaves=IntRange(2, 256), ...),
            n_trials=50,
            path_save_dir="tuner_outputs",
            overwrite=True,
        )
        Parameters.LightGBM(tune=True, tuner=tuner, ...)      # var A
        Parameters.LightGBM(tune=True, tuner=tuner, ...)      # var B, same tuner

    Every routing call below (run/run_lightgbm/run_estimator) builds a FRESH
    optuna study - reusing one study across variables would silently mix
    each variable's (unrelated) trials into the same search, and
    study.best_params/best_value would then reflect whichever variable
    happened to score best overall, not the one you just tuned. Only
    space/n_trials/direction/seed/path_save_dir/overwrite are shared state;
    the study itself never is.

    Three ways to use it, in increasing order of how much you write:
    - run_lightgbm([(train_data, params), ...]) - built-in LightGBM routing
      (cross-validation of one or more lgb.Dataset, scored on each model's own
      loss, or `objective`).
    - run_estimator(estimator, X, y, cv=..., scoring=..., fit_params=...) -
      built-in sklearn routing, argument names matching
      sklearn.model_selection's own (GridSearchCV-style: clone(estimator)
      .set_params(**trial_params) per trial).
    - run(score_fn) - the escape hatch for anything else: score_fn(params:
      dict) -> float is called once per trial with that trial's suggested
      hyperparameters; fit/score however you need to, inside your own
      closure. run_lightgbm/run_estimator are themselves just score_fn
      closures built for you and passed to this same method.

    Parameters
    ----------
    space : HyperparameterSpace
        The ranges to search, e.g. num_leaves=IntRange(4, 64, log=True).
    n_trials : int, optional
        Trials per variable. By default 50.
    direction : str, optional
        "minimize" or "maximize", for run(). By default "minimize".
    objective : Objective | None, optional
        What a LightGBM trial is scored on. By default None, the loss of the
        model that's being tuned: log loss for a y/n, squared error for a
        mean and the quantile loss for a quantile.
    seed : int, optional
        Seed for the sampler. By default 0, a new random seed.
    sampler : optuna.samplers.BaseSampler, optional
        By default optuna's TPE sampler.
    path_save_dir : str, optional
        Where each variable's results are saved and read back by later
        runs. By default "" (not saved).
    overwrite : bool, optional
        Tune again even when saved results exist. By default False.
    """

    def __init__(
        self,
        space: HyperparameterSpace,
        n_trials: int = 50,
        direction: str | None = None,
        objective: Objective | None = None,
        seed: int = 0,
        sampler=None,
        path_save_dir: str = "",
        overwrite: bool = False,
    ):
        self.space = space
        self.n_trials = n_trials
        #   objective is only meaningful to run_lightgbm (its own default,
        #       overridable per-call) - kept here too so it, like
        #       path_save_dir/overwrite, only needs setting once even
        #       though the same tuner gets reused across several variables.
        self.objective = objective
        self.direction = direction or "minimize"
        self.seed = seed if seed != 0 else generate_seed()
        self._sampler = sampler
        #   A directory, not a single file - the same tuner is typically
        #       reused across several variables. path_save (the actual file
        #       for one model's result) and about (what the file says it's
        #       for) are set by the caller right before each tuning pass:
        #       see SRMI._preprocess_tune and Variable.path_tuned().
        self.path_save_dir = path_save_dir
        self.overwrite = overwrite
        self.path_save = ""
        self.about: dict = {}

    @classmethod
    def default(cls, fixed: list[str] | None = None) -> Tuner | None:
        """
        The tuner Parameters.LightGBM() uses when none is given: 20 trials
        over tree size, leaf size, learning rate and number of trees, scored
        on the model's own loss for held-out people. Settings in
        `fixed` (the ones the user set) aren't searched; None if that leaves
        nothing to search.
        """
        fields = {
            "num_leaves": IntRange(2, 64, log=True),
            "min_data_in_leaf": IntRange(10, 500, log=True),
            "learning_rate": FloatRange(0.02, 0.2, log=True),
            "num_iterations": IntRange(10, 500, log=True),
        }
        fields = {k: v for k, v in fields.items() if k not in (fixed or [])}
        if not fields:
            return None
        return cls(space=HyperparameterSpace(**fields), n_trials=20)

    def _new_study(self, direction: str):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = self._sampler or optuna.samplers.TPESampler(seed=self.seed)
        return optuna.create_study(direction=direction, sampler=sampler)

    def run(
        self, score_fn: Callable[[dict], float], direction: str | None = None
    ) -> dict:
        """
        The generic primitive every routing method (including your own) is
        built on: score_fn(params: dict) -> float is called once per trial.
        Runs a FRESH study every call, saves the result to path_save (if
        set) and returns study.best_params.
        """
        return self._run(score_fn, direction or self.direction)

    def _run(self, score_fn: Callable[[dict], float], direction: str, **how) -> dict:
        best_params, score = self._search(score_fn, self.space, direction)
        self._save(best_params, score=score, **how)
        return best_params

    def _search(self, score_fn: Callable[[dict], float], space: HyperparameterSpace, direction: str) -> tuple[dict, float]:
        study = self._new_study(direction=direction)

        def _objective(trial):
            return score_fn(space.suggest(trial))

        study.optimize(_objective, n_trials=self.n_trials)

        logger.info(f"Tuner: {len(study.trials)} trials finished")
        logger.info(f"Tuner: best value = {study.best_value:.5f}")
        logger.info(f"Tuner: best params = {study.best_params}")

        return dict(study.best_params), study.best_value

    def _save(self, best_params: dict, **how) -> None:
        """The settings, and what they're for: about (from the caller) and how they were chosen."""
        if self.path_save != "":
            create_folders_if_needed([os.path.dirname(self.path_save)], quietly=True)
            saved = {**self.about, "settings": best_params, **how, "trials": self.n_trials, "seed": self.seed}
            with open(self.path_save, "w", encoding="utf-8") as f:
                #   (numpy's numbers as Python's)
                json.dump(saved, f, indent=2, default=lambda value: value.item())

    def run_lightgbm(
        self,
        models: list[tuple],
        folds: int = 5,
        test_data=None,
        objective: Objective | None = None,
    ) -> dict:
        """
        One set of settings for one or more LightGBM models of the same rows
        (a variable and its log, or some quantiles).

        Each trial is scored by cross-validation, always with the same folds,
        on the loss of the model itself. With more than one model, it's the
        average of their losses, each as a share of the loss of a constant, as
        they can be in different units.

        If num_iterations is searched (an IntRange), it isn't guessed: each
        trial grows up to the most trees, and the loss after each one says how
        many are best.

        Parameters
        ----------
        models : list[tuple]
            (lgb.Dataset, its parameters) for each one.
        folds : int, optional
            By default 5.
        test_data : lgb.Dataset, optional
            Score one model on these rows instead of cross-validating.
        objective : Objective, optional
            Another score than the model's own loss. By default the tuner's.
        """
        objective = objective or self.objective
        #   (not .num_data(), which prepares the data, before _losses() has set how)
        n = len(models[0][0].get_label())
        fold_of = RandomNumberGenerator().permutation(n) % folds
        splits = [(np.flatnonzero(fold_of != i), np.flatnonzero(fold_of == i)) for i in range(folds)]

        def _losses(data, params: dict, rounds: int) -> np.ndarray:
            """After each tree."""
            import lightgbm as lgb

            params = {k: v for k, v in params.items() if k not in ("metric", "num_iterations")}
            #   (min_data_in_leaf changes between trials, so the data can't be prepared for one value of it)
            params["feature_pre_filter"] = False
            if objective is not None:
                params["metric"] = _METRICS[objective]
            losses = []

            def _record(env):
                _, _, loss, higher_is_better = env.evaluation_result_list[0][:4]
                losses.append(-loss if higher_is_better else loss)

            _record.order = 0
            stop = [_record, lgb.early_stopping(_PATIENCE, verbose=False)]
            if test_data is not None:
                lgb.train(params, data, num_boost_round=rounds, valid_sets=[test_data], callbacks=stop)
            else:
                lgb.cv(params, data, num_boost_round=rounds, folds=splits, callbacks=stop)
            return np.asarray(losses)

        #   A model that hasn't learned anything
        constant = [_losses(data, {**params, "learning_rate": 1e-12}, 1)[0] for data, params in models]

        space, choose_rounds = self.space, isinstance(self.space.fields.get("num_iterations"), IntRange)
        if choose_rounds:
            trees = space.fields["num_iterations"]
            space = HyperparameterSpace(**{k: v for k, v in space.fields.items() if k != "num_iterations"})
        best = dict(loss=np.inf, rounds=None)

        def _score(trial_params: dict) -> float:
            total = 0
            for (data, params), nothing in zip(models, constant):
                params = {**params, **trial_params}
                rounds = trees.high if choose_rounds else params.get("num_iterations", 100)
                losses = _losses(data, params, rounds)
                #   (one that stopped early: as it was at the end)
                losses = np.append(losses, np.repeat(losses[-1], rounds - len(losses)))
                total = total + losses / max(abs(nothing), 1e-12)
            total = total / len(models)
            if not choose_rounds:
                return float(total[-1])
            rounds = trees.low + int(np.argmin(total[trees.low - 1 :]))
            loss = float(total[rounds - 1])
            if loss < best["loss"]:
                best.update(loss=loss, rounds=rounds)
            return loss

        best_params, loss = self._search(_score, space, "minimize") if space.fields else ({}, None)
        if choose_rounds:
            if not space.fields:
                _score({})
            best_params["num_iterations"] = best["rounds"]
            logger.info(f"Tuner: best num_iterations = {best['rounds']}")
            loss = best["loss"]
        self._save(
            best_params, score=loss, score_is="cross-validated loss, as a share of a constant's",
            loss=[objective.name if objective else str(params.get("objective", "regression")) for _, params in models],
            rows=n, folds=folds if test_data is None else None,
        )  # fmt: skip
        return best_params

    def run_estimator(
        self,
        estimator,
        X,
        y,
        cv: int = 3,
        scoring: str = "neg_root_mean_squared_error",
        fit_params: dict | None = None,
        direction: str = "maximize",
    ) -> dict:
        """
        sklearn-style CV, argument names matching sklearn.model_selection's
        own (GridSearchCV/cross_val_score: `cv`, `scoring`, `fit_params`) so
        this reads like ordinary sklearn code. For each trial, clones
        `estimator` (an unfitted, already-constructed sklearn-compatible
        estimator - the same clone()+set_params() idiom GridSearchCV itself
        uses), sets that trial's suggested hyperparameters on the clone,
        fits/scores it across `cv` folds (a fixed fold assignment reused
        across every trial, so score differences reflect hyperparameter
        differences, not fold-split noise), and returns the mean fold score.

        Splitting is done natively in polars: X (and y and any per-row
        fit_params, e.g. sample_weight) are attached as columns on one
        combined frame alongside a random fold-id column, then
        `partition_by(fold_id, include_key=False)` both groups AND drops
        the fold-id column in one step - so it can never leak into X as a
        feature. This is this codebase's own native dataframe library
        (used everywhere else in survey_kit) rather than reaching for
        sklearn's private `_safe_indexing` (no backward-compatibility
        guarantee per its own docstring) or supporting pandas (not used
        anywhere in this codebase).

        Parameters
        ----------
        estimator : sklearn-compatible estimator
            An unfitted, already-constructed instance (e.g.
            `RandomForestRegressor()`) - cloned fresh for every trial/fold,
            never fit in place.
        X : polars.DataFrame | numpy.ndarray
            Already numeric/model-matrix-ready training data - a polars
            DataFrame (as Impute._prepare_tuning_data produces - needed to
            keep XGBoost's/CatBoost's native categorical dtype intact
            through to .fit()) or a plain numpy array (wrapped into a
            polars DataFrame internally). No pandas.
        y : array-like
            Target values, length matching X.
        cv : int, optional
            Number of cross-validation folds, by default 3.
        scoring : str, optional
            Any sklearn scoring string (sklearn.metrics.get_scorer_names()),
            by default "neg_root_mean_squared_error".
        fit_params : dict, optional
            Extra keyword arguments passed to every fold's .fit() call (e.g.
            {"sample_weight": w}) - split to each fold the same way X/y
            are, if array-like of matching length; passed as-is otherwise.
            By default None.
        direction : str, optional
            "maximize" or "minimize" - by default "maximize" (matching
            sklearn's own scorer convention, where higher is better - hence
            "neg_..." for error metrics).
        """
        import numpy as np
        import polars as pl
        from sklearn.base import clone
        from sklearn.metrics import get_scorer

        fit_params = fit_params or {}
        scorer = get_scorer(scoring)
        n_rows = len(y)

        X_df = X if isinstance(X, pl.DataFrame) else pl.DataFrame(X)

        #   Same fold assignment reused across every trial (computed once,
        #       not inside _score), so score differences reflect
        #       hyperparameter differences, not fold-split noise. Same
        #       idiom as everywhere else this codebase draws a random
        #       generator (see utilities.cross_fit.CrossFit's own
        #       identical fold-assignment draw for the LightGBM/
        #       RandomForest/etc. cv_folds mechanism) - RandomNumberGenerator(),
        #       not a bare np.random.default_rng(). No set_seed() call here -
        #       SRMI.run() already seeds Python's random module once, at the
        #       top of the whole run; calling set_seed() again here (with
        #       self.seed, a DIFFERENT value than SRMI's own run seed) would
        #       reset that global state mid-run, perturbing every other
        #       random draw that happens afterward.
        rng = RandomNumberGenerator()
        fold_id = rng.integers(0, cv, size=n_rows)

        y_col = "___tuner_y___"
        #   Only fit_params values shaped like one-per-row (e.g.
        #       sample_weight) get bundled as columns and split per fold -
        #       anything else (a scalar, or already fixed for the whole
        #       fit) is passed through to every fold unchanged.
        sliceable_fit_params = {
            k: v for k, v in fit_params.items() if hasattr(v, "__len__") and len(v) == n_rows
        }
        fit_param_cols = {k: f"___tuner_fit_param_{k}___" for k in sliceable_fit_params}

        combined = X_df.with_columns(
            [
                pl.Series(y_col, np.asarray(y)),
                pl.Series("___fold_id___", fold_id),
            ]
            + [
                pl.Series(col, np.asarray(sliceable_fit_params[k]))
                for k, col in fit_param_cols.items()
            ]
        )
        extra_cols = [y_col, *fit_param_cols.values()]

        folds = {
            key[0]: df
            for key, df in combined.partition_by(
                "___fold_id___", include_key=False, as_dict=True
            ).items()
        }

        def _fold_data(df_fold: pl.DataFrame):
            X_fold = df_fold.drop(extra_cols)
            y_fold = df_fold[y_col].to_numpy()
            fold_fit_params = dict(fit_params)
            for k, col in fit_param_cols.items():
                fold_fit_params[k] = df_fold[col].to_numpy()
            return X_fold, y_fold, fold_fit_params

        def _score(trial_params: dict) -> float:
            scores = []
            for foldi in range(cv):
                test_df = folds.get(foldi)
                train_parts = [df for k, df in folds.items() if k != foldi]
                if test_df is None or not train_parts:
                    #   Can happen with very small data / large cv - no
                    #       rows landed in this fold at all.
                    continue
                train_df = pl.concat(train_parts, how="vertical")

                X_train, y_train, fold_fit_params = _fold_data(train_df)
                X_test, y_test, _ = _fold_data(test_df)

                model = clone(estimator).set_params(**trial_params)
                model.fit(X_train, y_train, **fold_fit_params)
                scores.append(scorer(model, X_test, y_test))

            return float(np.mean(scores))

        return self._run(_score, direction, score_is=scoring, rows=n_rows, folds=cv)
