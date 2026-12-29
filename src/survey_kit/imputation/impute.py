from __future__ import annotations
from typing import TYPE_CHECKING, Callable, Iterator

import os
import json
from contextlib import contextmanager
import logging
import narwhals as nw
import narwhals.selectors as cs
from narwhals.typing import IntoFrameT
import polars as pl
import numpy as np
from copy import deepcopy
from survey_kit_formula import ModelSpec

from ..utilities.logging import set_logging


from ..utilities.dataframe import (
    safe_height,
    print_longer_table,
    join_list,
    concat_wrapper,
    NarwhalsType,
    drop_if_exists,
    safe_upcast_list,
    safe_columns,
    winsorize_by_percentiles,
)
from ..utilities.compress import compress_df
from ..utilities.formula_builder import FormulaBuilder
from ..utilities.inputs import create_folders_if_needed

from ..orchestration.config import Config
from ..statistics.basic_calculations import calculate_by, quantile_column
from ..statistics.statistics import Statistics
from ..statistics.calculator import StatCalculator

from ..utilities.random import RandomNumberGenerator, generate_seed

from ..utilities.rounding import drb_round_table

from .utilities.draw_from_quantiles import DrawFromQuantileVectors
from .utilities.lightgbm_wrapper import Survey_kit_Lightgbm as kit_lightgbm
from .utilities.lightgbm_wrapper import is_binary_objective, mean_importance, size_defaults
from .utilities.cross_fit import CrossFit, fold_count, informative_donors
from .utilities.tuning import load_tuned_params
from .utilities.leaf_donor_matching import (
    AVOID,
    RandomTreeHotDeck,
    draw_from_cells,
    extract_leaf_indices,
    leaf_cooccurrence_match,
)
from .utilities.pmm_matching import group_codes, match_nearest, match_nearest_brute, match_nearest_k
from .utilities.match_targets import prediction_columns, with_target
from .utilities import category_effects
from .utilities.category_steps import StepModel, split, step_codes, step_models
from .utilities.group_effects import group_effects
from .utilities.group_sets import describe, group_columns, group_sets
from .utilities.joint_draws import JointDraws
from .utilities.crossed_intercepts import (
    draw_intercepts,
    encode_groups,
    fit_intercepts,
    fit_linear,
    logit_gibbs,
)
from .utilities.category_stats import category_stats_long, category_stats_wide
from .utilities.random_intercepts import (
    GIBBS_KEEP,
    gibbs_burn_in,
    logit_offset_group_effects,
)
from .variable import Variable, missing_predictors_message
from . import groups as unit_groups
from . import imputer as own_model
from .parameters import (
    Parameters,
    multinomial_forest_parameters,
    random_forest_classifier,
)
from .selection import Selection

if TYPE_CHECKING:
    from .srmi import SRMI

from .. import logger


def _logit():
    """
    The Logit model: scikit-learn's LogisticRegression with Newton steps
    (newton-cholesky), which converges in a few iterations when there are
    many more rows than predictors. The default lbfgs often stopped at its
    100-iteration limit short of convergence on unscaled survey predictors,
    and took much longer.
    """
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(solver="newton-cholesky")


class Impute:
    """
    Manages the imputation process for a single variable.

    This class coordinates the specific imputation method (regression, LightGBM,
    hot deck, etc.) for one variable in one implicate.

    Parameters
    ----------
    df : IntoFrameT
        The data needed to run the imputation model
    parent : SRMI
        Reference to the parent SRMI instance
    variable : Variable
        SRMI.Variable object with imputation specifications
    index : list
        Unique identifier columns for observations
    variable_number : int
        Position of this variable in the imputation sequence
    implicate_number : int
        Current implicate number
    weight : str, optional
        Weight variable name, by default ""
    path_diagnostics : str, optional
        Path for saving diagnostic logs, by default ""
    """

    def __init__(
        self,
        df: IntoFrameT,
        parent: SRMI,
        variable: Variable,
        index: list,
        variable_number: int,
        implicate_number: int,
        weight: str = "",
        path_diagnostics: str = "",
    ):
        self.df = df
        self.parent = parent
        #   Put a copy of the variable here, but
        #       only a copy, since it might get edited and
        #       I don't want to affect the original variable object
        self.variable = deepcopy(variable)
        self.index = index
        self.weight = weight

        self.original_variable = variable

        #   Summary tables for each variable, or only for each iteration
        #       (Implicate._iteration_summary_stats)
        self.verbose = getattr(parent, "verbose", True)

        if path_diagnostics != "":
            #   set_logging closes any handlers SRMI_Impute_Variable still has
            #       from a prior variable, so this log isn't also written to
            #       (or held open by) an earlier one
            self.logging = set_logging(
                path_log=os.path.normpath(path_diagnostics),
                to_console=self.verbose and not self.parent.parallel.enabled,
                force=True,
                name="SRMI_Impute_Variable",
                level=logging.INFO,
            )
        else:
            self.logging = logger

        self.df_post_impute_statistics = None
        #   SRMI.convergence()'s chainMean/chainVar equivalent - only
        #       actually set inside _post_impute_statistics, which isn't
        #       always reached (e.g. "No rows to impute" short-circuits
        #       before it) - default None here so Implicate._impute_variable
        #       can always read these attributes safely either way.
        self.chain_mean = None
        self.chain_std = None
        #   Tabulate-style donors-vs-imputed stats for non-numeric (string/
        #       categorical) imputed/donated columns - the categorical
        #       counterpart of df_post_impute_statistics. Long format, see
        #       utilities/category_stats.py. None if there were none.
        self.df_category_stats = None
        self._category_stats_pass = 0
        self.current_by = {}
        #   Warnings worth seeing after the run (see _warn) - the Implicate
        #       stamps them with iteration/variable and keeps them
        self.warning_records = []

        self.variable_number = variable_number
        self.implicate_number = implicate_number

    def __del__(self):
        #   Remove circular reference to SRMI
        self.parent = None

    def run(self) -> IntoFrameT:
        """
        Execute the imputation for this variable.

        Routes to the appropriate imputation method based on variable.modeltype
        and handles by-group processing if specified.

        Returns
        -------
        IntoFrameT
            Updated dataframe with imputed values
        """

        self.rounds_group = self._rounds_group(self.df)

        #   Don't do things separately for each by group in these
        if self.variable.modeltype == Variable.ModelType.StatMatch:
            df = self.statmatch()

        elif self.variable.modeltype == Variable.ModelType.HotDeck:
            df = self.hotdeck()

        else:
            if not self.variable.selection.select_within_by:
                self._run_selection()

            #   Do the imputation separately for each by group (if applicable)
            if len(self.variable.By) > 0:
                df_by = self.df.lazy().collect().partition_by(self.variable.By)
            else:
                df_by = [self.df]

            for idf in range(len(df_by)):
                if len(self.variable.By) > 0:
                    self.current_by = (
                        NarwhalsType(df_by[idf])
                        .to_polars()
                        .select(self.variable.By)
                        .head(1)
                        .row(0, named=True)
                    )
                    self.logging.info(f"     By: {self.current_by}")
                if self.variable.selection.select_within_by:
                    self._run_selection(df=df_by[idf])

                if self.variable.modelfunction is not None:
                    df_by[idf] = self.variable.modelfunction(self, df=df_by[idf])
                elif isinstance(self.variable.modeltype, own_model.Imputer):
                    df_by[idf] = self.own_model(df=df_by[idf])
                elif self.variable.modeltype in (
                    Variable.ModelType.Regression,
                    Variable.ModelType.RandomForest,
                    Variable.ModelType.XGBoost,
                    Variable.ModelType.CatBoost,
                    Variable.ModelType.SklearnModel,
                ):
                    #   RandomForest/XGBoost/CatBoost/SklearnModel are all
                    #       "regression with a different model plugged in"
                    #       - see Parameters.RandomForest() etc. and
                    #       _run_regression's estimator handling.
                    df_by[idf] = self.regression(df=df_by[idf])
                elif self.variable.modeltype == Variable.ModelType.LightGBM:
                    df_by[idf] = self.lightgbm(df=df_by[idf])
                elif self.variable.modeltype == Variable.ModelType.Multinomial:
                    df_by[idf] = self.multinomial(df=df_by[idf])
                elif self.variable.modeltype == Variable.ModelType.OrderedCategorical:
                    df_by[idf] = self.ordered_categorical(df=df_by[idf])
                elif self.variable.modeltype == Variable.ModelType.TwoSampleRegression:
                    df_by[idf] = self.two_sample_regression(df=df_by[idf])
                self.logging.info("\n\n\n\n")
            if len(df_by) == 1:
                df = df_by[0]
            else:
                self.logging.info(
                    f"     Putting the partitioned file back together for {self.variable.By}"
                )
                df = concat_wrapper(df_by, how="diagonal")

        return df

    def _run_selection(self, df: IntoFrameT | None = None):
        if df is None:
            df = self.df

        if self.variable.selection.method != Selection.Method.No:
            self.logging.info(
                f"     Running variable selection: {self.variable.selection.method}"
            )

            [fb, _, _] = self.variable.process_model(df=df, NoConstant=True)
            selected_model = self.variable.selection.run(
                df=df,
                y=self.variable.impute_var,
                formula=fb.formula,
                weight=self.weight,
            )

            self.variable = deepcopy(self.original_variable)
            self.variable.model = self.variable.union_required_predictors(
                selected_model
            )

    ##########################################################
    ##########################################################
    #   Imputation functions - Start
    ##########################################################
    ##########################################################
    def statmatch(self, df: IntoFrameT | None = None) -> IntoFrameT:
        """
        Perform statistical matching imputation.

        Randomly matches donors and recipients within cells defined
        by matching variables.

        Parameters
        ----------
        df : IntoFrameT | None, optional
            Input dataframe, uses self.df if None

        Returns
        -------
        IntoFrameT
            Dataframe with statistically matched values
        """
        if df is None:
            df = self.df

        self.logging.info("     Imputation using statistical matching")
        #   Vars to keep
        keep_vars = []
        #   Vars to donate
        donate_vars = [self.variable.impute_var]

        #   Keep the merge keys
        keep_vars.extend(self.index)

        #   Keep the variable to be imputed
        keep_vars.append(self.variable.impute_var)

        #   Keep any additional variables to be imputed
        if len(self.variable.parameters["donate_list"]) > 0:
            keep_vars.extend(self.variable.parameters["donate_list"])
            donate_vars.extend(self.variable.parameters["donate_list"])

        #   Model variables
        for modeli in self.variable.parameters["model_list"]:
            keep_vars.extend(modeli)

        if len(self.variable.By) > 0:
            keep_vars.extend(self.variable.By)

        #   Donor selection weight (see _statmatch_merge), and the SRMI's
        #       survey weight for _post_impute_statistics - a different
        #       column whenever bootstrap is enabled
        if self.weight != "":
            keep_vars.append(self.weight)
        if self.original_variable.weight != "":
            keep_vars.append(self.original_variable.weight)

        #   Dedupe preserving order - list(set(...)) would reorder based
        #   on Python's per-process string hash randomization, silently
        #   breaking determinism/replicability across runs even with a
        #   fixed seed (this feeds the model's own predictor column
        #   order).
        donate_vars = list(dict.fromkeys(donate_vars))
        keep_vars = list(dict.fromkeys(keep_vars))

        df_donors = self.df_model(df=df, keep_vars=keep_vars, drop_imputed=True)
        df_recipients = self.df_impute(df=df, keep_vars=keep_vars)

        if safe_height(df_recipients) == 0:
            self.logging.info("No rows to impute")
            return df

        nToMatch = safe_height(df_recipients)

        #   Is there a by?, if so, fall back to it lastby
        all_models_pre = self.variable.parameters["model_list"].copy()

        #   Remove any duplicates
        all_models = []
        for modi in all_models_pre:
            modi.sort()

            if modi not in all_models:
                all_models.append(modi)

        if len(self.variable.By) > 0:
            all_models.append([])

        self.logging.info(all_models)
        for modeli in all_models:
            modeli = modeli.copy()

            #   Add the by group to the model, if needed
            if len(self.variable.By) > 0:
                modeli.extend(self.variable.By)

            self.current_by = modeli

            if safe_height(df_recipients) > 0:
                (df_matched, df_recipients) = self._statmatch_merge(
                    df_donors=df_donors,
                    df_recipients=df_recipients,
                    donate_vars=donate_vars,
                    model=modeli,
                )

                df = self._apply_hotdeck_statmatch_result(
                    df=df,
                    df_donors=df_donors,
                    df_matched=df_matched,
                    donate_vars=donate_vars,
                    nToMatch=nToMatch,
                )

        #   Whoever's still unmatched after every model_list level (including
        #       every dropped-down sequential_drop level) gets matched fully
        #       at random, with a warning, instead of staying unmatched.
        df = self._match_remaining_at_random(
            df=df,
            df_donors=df_donors,
            df_recipients=df_recipients,
            donate_vars=donate_vars,
            nToMatch=nToMatch,
            match_fn=self._statmatch_merge,
        )

        #   Done - return the dataframe
        return df

    def lightgbm(self, df: IntoFrameT | None = None) -> IntoFrameT:
        """
        Perform LightGBM-based imputation.

        Uses gradient boosting for prediction, with options for quantile
        regression and PMM for final value assignment.

        Parameters
        ----------
        df : IntoFrameT | None, optional
            Input dataframe, uses self.df if None

        Returns
        -------
        IntoFrameT
            Dataframe with LightGBM-imputed values
        """
        if df is None:
            df = self.df

        if self.variable.parameters.get("steps"):
            return self._lightgbm_in_steps(df)

        self.logging.info("     Imputation using LightGBM")

        df_impute = self.df_impute(df=df)
        df_model = self.df_model(df=df)

        if safe_height(df_impute) == 0:
            self.logging.info("No rows to impute")
            return df

        models, df_winsor = self._lightgbm_models(df_model)
        self._lightgbm_start_from(models[0], self._lightgbm_prior_intercepts(df_model))
        if path := self.variable.path_tuned():
            for model in models:
                #   (a By group's donors can need a step that wasn't tuned)
                model.load_tuned_parameters(path=path, error_on_missing=self.variable.step_of is None)

        #   Run the LightGBM models
        run = self._lightgbm_quantiles if self.variable.parameters["quantiles"] else self._lightgbm_simple
        return run(models=models, df=df, df_model=df_model, df_impute=df_impute, df_winsor=df_winsor)

    def _lightgbm_models(self, df_model: IntoFrameT) -> tuple[list[kit_lightgbm], IntoFrameT]:
        """
        The models for these donors, not fit yet, which share their settings:
        one for each quantile, or for each of pmm's match_on. lightgbm() runs
        them, and models_to_tune() gives them to the tuner. Also the donors as
        the models see them, with any limits on extreme values (winsor=).
        """
        name = self.variable.impute_var
        df_fit, winsorized = df_model, False
        if self.variable.parameters.get("error") == Parameters.ErrorDraw.pmm:
            df_fit, winsorized = self._pmm_winsorize_for_fit(df_model)
        if winsorized:
            #   Only for the models: donors in df_model have their own values
            df_fit = nw.from_native(df_fit).drop(self._PMM_WINSOR_TRUE_VALUE_COL).to_native()
        #   Settings scaled to the donors, under anything set or tuned. And imputation
        #       fits use every donor
        parameters = {
            **size_defaults(informative_donors(df_model, name)),
            **(self.variable.parameters["parameters"] or {}),
            "test_size": 0,
        }
        if quantiles := self.variable.parameters.get("quantiles"):
            fits = [(df_fit, dict(objective="quantile", alpha=q)) for q in quantiles]
        else:
            match_on = self._match_on(df_model)
            fits = [(with_target(df_fit, name, match_on, i), {}) for i in range(len(match_on))]
        models = [
            kit_lightgbm(
                df=df, y=name, formula=self.variable.model, weight=self.weight, parameters={**parameters, **settings}
            )
            for df, settings in fits
        ]
        return models, df_fit

    def _step_models(self, df: IntoFrameT) -> list[StepModel]:
        name = self.variable.impute_var
        donors = NarwhalsType(self.df_model(df=df, keep_vars=[name])).to_polars().lazy().collect()[name]
        return step_models(self.variable, donors) if donors.len() else []

    def tuned_variables(self) -> list[Variable]:
        """The variables with tuned settings of their own: this one, or its steps."""
        if self.variable.parameters.get("steps"):
            return [step.variable for step in self._step_models(self.df)]
        return [self.variable]

    def models_to_tune(self) -> Iterator[tuple[Variable, list[kit_lightgbm], int, dict]]:
        """
        The LightGBM models that lightgbm() fits, for the tuner, which has no
        idea of its own of what they are: the variable (or each of its steps),
        its models, which share their settings (one for each quantile or each
        match_on), how many folds they're cross-fit with, and a description.
        lightgbm() reads what's chosen from variable.path_tuned().
        """
        if self.variable.parameters.get("steps"):
            for step in self._step_models(self.df):
                impute = Impute(
                    df=step.add_to(self.df), parent=self.parent, variable=step.variable, index=self.index,
                    variable_number=self.variable_number, implicate_number=self.implicate_number, weight=self.weight,
                )  # fmt: skip
                for variable, models, folds, about in impute.models_to_tune():
                    answers = step.categories.filter(pl.Series(step.asked)).to_list()
                    if step.target.dtype == bool:
                        about["yes"] = step.categories.filter(pl.Series(step.asked & step.target)).to_list()
                    yield variable, models, folds, {**about, "asked_of": answers}
            return

        name = self.variable.impute_var
        df_model = self.df_model(df=self.df)
        models, _ = self._lightgbm_models(df_model)
        owner, model = self.variable.tuned_as()
        quantiles = self.variable.parameters.get("quantiles") or []
        predicts = [f"quantile {q}" for q in quantiles] or [name if t is None else str(t) for t in self._match_on(df_model)]
        about = dict(variable=owner, model=model, predicts=predicts)
        #   (5 folds if the imputation doesn't cross-fit)
        folds = fold_count(self.variable.parameters.get("cv_folds", 0), df_model, name)
        folds = folds if folds > 1 else 5
        self._start_from_groups(models, df_model, folds)
        if groups := self.variable.parameters.get("group_levels"):
            about["group_levels"] = groups
        yield self.variable, models, folds, about

    def _lightgbm_in_steps(self, df: IntoFrameT) -> IntoFrameT:
        """An ordered category in steps, each of them a model of its own: see step_models()."""
        whole = self.variable
        name = whole.impute_var
        steps = self._step_models(df)
        if not steps or safe_height(self.df_impute(df=df, keep_vars=[name])) == 0:
            self.logging.info("No rows to impute")
            return df

        before = (self.df_post_impute_statistics, self.df_category_stats, self._category_stats_pass)
        for step in steps:
            asked = step.categories.filter(pl.Series(step.asked)).to_list()
            self.logging.info(f"     {step.label}: {asked[:20]}")
            self.variable = step.variable
            try:
                df = self.lightgbm(step.add_to(df))
            finally:
                self.variable = whole
            if getattr(self, "rounds_group", None) is not None:
                #   The first ones drawn see the others' answers to this step in the next one
                df = unit_groups.with_features(df, self.parent.groups, variables=unit_groups.changed_by(step.variable), without_me=True)
            df = step.remove_from(df)

        #   What's reported is the category
        self.df_post_impute_statistics, self.df_category_stats, self._category_stats_pass = before
        frames = [self.df_model(df=df), self.df_impute(df=df)]
        if not steps[0].categories.dtype.is_numeric():
            frames = [
                NarwhalsType(frame).from_polars(
                    rows.with_columns(self._category_ranks(rows, list(whole.parameters["categories"])))
                )
                for frame in frames
                for rows in [NarwhalsType(frame).to_polars().lazy().collect()]
            ]
        donated = [name, *(whole.parameters.get("donate_list") or [])]
        self._post_impute_statistics(df_model=frames[0], df_impute=frames[1], donate_vars=donated)
        return df

    def regression(self, df: IntoFrameT | None = None) -> IntoFrameT:
        """
        Perform regression-based imputation.

        Parameters
        ----------
        df : IntoFrameT | None, optional
            Input dataframe, uses self.df if None

        Returns
        -------
        IntoFrameT
            Dataframe with regression-based imputed values
        """

        if df is None:
            df = self.df

        #   "model" (the RegressionModel enum) is only meaningful for
        #       plain OLS/Logit - RandomForest()/XGBoost()/CatBoost()/
        #       SklearnModel() don't set it at all (they set "estimator"
        #       instead), so log/derive the model choice from
        #       self.variable.modeltype, which is accurate either way.
        regmodel = self.variable.parameters.get("model")
        self.logging.info(f"     Imputation using {self.variable.modeltype.name}")

        [fb, _, model_vars] = self.variable.process_model(df)
        # fb = FormulaBuilder(df=df)
        # fb.formula = f"{self.variable.impute_var}{self.variable.model}"
        # model_vars = fb.columns
        keep_vars = model_vars + self.index

        #   categorical_feature columns are deliberately left out of a
        #       formula-string model= (see
        #       Variable._validate_estimator_available /
        #       _run_regression's raw-column concat), so process_model's
        #       model_vars won't include them - add them here or they'd
        #       get dropped by the df_model/df_impute select below before
        #       _run_regression ever sees them. No-op for the list-model
        #       branch, where they're already part of model_vars.
        categorical_feature = self.variable.parameters.get("categorical_feature")
        if categorical_feature:
            for vari in categorical_feature:
                if vari not in keep_vars:
                    keep_vars.append(vari)

        if self.weight != "":
            #   Already there when the weight is also a predictor (e.g. as
            #       SRMI adds it with group_levels)
            if self.weight not in keep_vars:
                keep_vars.append(self.weight)
            if self.weight not in model_vars:
                model_vars.append(self.weight)

        #   self.weight (used for sample_weight, above) and
        #       self.original_variable.weight (the SRMI's survey
        #       weight, read only by _post_impute_statistics's descriptive
        #       display below) are DIFFERENT columns whenever bootstrap is
        #       enabled - self.weight becomes the bootstrap replicate
        #       weight then (a perturbation of the survey weight).
        #       Both need to already be present in df_model/df_impute, or
        #       _post_impute_statistics fails looking for a column that
        #       was never fetched.
        if (
            self.original_variable.weight != ""
            and self.original_variable.weight not in keep_vars
        ):
            keep_vars.append(self.original_variable.weight)

        #   group_levels (Parameters.Regression()/RandomForest()/etc.) -
        #       the nested random-intercept columns (e.g. state, county,
        #       hhid) need to be present for _run_regression, and the PRIOR
        #       iteration's persisted intercept estimates (if this isn't the
        #       first iteration) ride along too, as the starting point for
        #       its backfitting - see _fit_group_intercepts.
        group_levels = self.variable.parameters.get("group_levels", [])
        if group_levels:
            for vari in group_columns(group_levels):
                if vari not in keep_vars:
                    keep_vars.append(vari)
            in_df = nw.from_native(df).lazy().collect_schema().names()
            n_targets = len(self.variable.parameters.get("match_on") or [None])
            keep_vars.extend(
                c for c in self._group_intercept_cols(n_targets) if c in in_df and c not in keep_vars
            )

        #   .get() with a pmm default, not a bare key lookup - a parameters
        #       dict built by hand may have no "error" key, and pmm is
        #       Parameters.Regression()'s own default.
        errordraw = self.variable.parameters.get("error", Parameters.ErrorDraw.pmm)

        #   Any other variables donated? Relevant for any donation-based
        #   error draw (assigns values via matching, not a direct draw) -
        #   PMM (knearest on scalar yhat) and leaf (tree leaf
        #   co-occurrence, RandomForest()/XGBoost()/CatBoost()/
        #   SklearnModel() only) both donate; Random computes the imputed
        #   value directly and never donates.
        if errordraw in (Parameters.ErrorDraw.pmm, Parameters.ErrorDraw.leaf):
            if len(self.variable.parameters["donate_list"]) > 0:
                keep_vars.extend(self.variable.parameters["donate_list"])

            #   donate_by groups are partitioned out of both df_model and
            #   df_impute in _find_nearest_neighbor_by/
            #   _leaf_match_donor_positions, so both need it kept. Only
            #   add names not already present - keep_vars isn't
            #   deduplicated here and .select() errors on a repeated name.
            for vari in self.variable.parameters["donate_by"]:
                if vari not in keep_vars:
                    keep_vars.append(vari)

        df_model = self.df_model(df=df, keep_vars=keep_vars)

        df_impute = self.df_impute(df=df, keep_vars=keep_vars)

        if safe_height(df_impute) == 0:
            self.logging.info("No rows to impute")
            return df

        b_winsorized = False
        if errordraw in (Parameters.ErrorDraw.pmm, Parameters.ErrorDraw.leaf):
            (df_model, b_winsorized) = self._pmm_winsorize_for_fit(df_model)

        with self._explain_missing_predictors(df_model, df_impute, model_vars):
            [df_model, df_impute, _, df_group_intercepts] = self._run_regression(
                df_model=df_model,
                df_impute=df_impute,
                model_vars=model_vars,
                formula=fb.formula,
                regmodel=regmodel,
            )

        if group_levels:
            df = self._persist_group_intercepts(df, df_group_intercepts, group_levels)

        #   ___prediction is computed now - safe to swap back to the true
        #   (un-winsorized) value before _regression_draw_errors's pmm/leaf
        #   branches use df_model as the donor pool.
        df_model = self._pmm_restore_true_value(df_model, b_winsorized)

        donate_vars = None
        if errordraw in (Parameters.ErrorDraw.pmm, Parameters.ErrorDraw.leaf):
            donate_vars = [self.variable.impute_var]
            if "donate_list" in self.variable.parameters:
                if len(self.variable.parameters["donate_list"]) > 0:
                    donate_vars.extend(self.variable.parameters["donate_list"])

        def _draw(rows):
            return self._regression_draw_errors(
                df_model=df_model, df_impute=rows, regmodel=regmodel, errordraw=errordraw
            )

        df, df_impute = self._draw_rounds(
            df=df,
            df_impute=df_impute,
            draw=_draw,
            predict=self._predict_recipients,
            merge_list=(
                donate_vars if donate_vars is not None else self.variable.impute_var
            ),
            keep_vars=keep_vars,
        )
        self._post_impute_statistics(
            df_model=df_model, df_impute=df_impute, donate_vars=donate_vars
        )

        return df

    @contextmanager
    def _explain_missing_predictors(self, df_model: IntoFrameT, df_impute: IntoFrameT, model_vars: list[str]):
        """If a model fails and some predictors are missing, say which ones they are."""
        try:
            yield
        except ValueError as e:
            predictors = [c for c in dict.fromkeys(model_vars) if c not in (self.variable.impute_var, self.weight)]
            missing = [
                c for c in predictors for rows in (df_model, df_impute)
                if c in safe_columns(rows)
                and nw.from_native(rows).lazy().select(nw.col(c).is_null().any()).collect().item()
            ]  # fmt: skip
            if not missing:
                raise
            message = missing_predictors_message(self.variable, list(dict.fromkeys(missing)))
            self.logging.error(message)
            raise ValueError(message) from e

    def own_model(self, df: IntoFrameT) -> IntoFrameT:
        """
        Impute with an SRMI.Imputer. One that returns predictions goes through
        regression(), as a scikit-learn-style estimator would. One that returns
        draws is fit here, and they're the imputed values.
        """
        imputer = self.variable.modeltype
        impute_var = self.variable.impute_var
        if imputer.draws_parameters:
            #   The survey weight, without the bootstrap
            self.weight = self.original_variable.weight
        prepare = own_model.fixed_categories(self.df)

        if not own_model.draws(imputer):
            self.variable.parameters = {
                **self.variable.parameters,
                "estimator": lambda: own_model.Estimator(
                    imputer, impute_var, grouped=bool(self.variable.parameters.get("group_levels"))
                ),
                "estimator_prepare_data": prepare,
            }
            return self.regression(df=df)

        self.logging.info(f"     Imputation using {imputer.name}, which makes its own draws")
        [fb, _, model_vars] = self.variable.process_model(df)
        weights = [w for w in (self.weight, self.original_variable.weight) if w != ""]
        keep_vars = list(dict.fromkeys(model_vars + self.index + weights))
        df_model = self.df_model(df=df, keep_vars=keep_vars)
        df_impute = self.df_impute(df=df, keep_vars=keep_vars)
        if safe_height(df_impute) == 0:
            self.logging.info("No rows to impute")
            return df

        donors = NarwhalsType(df_model).to_polars().lazy().collect()
        dtype = donors.schema[impute_var]

        def _matrix(rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
            X, X_rows, _ = self._build_model_matrix(donors, rows, formula=fb.formula)
            return prepare(X, X_rows)

        nw_rows = NarwhalsType(df_impute)
        columns = None
        model = None

        def _draw(rows):
            nonlocal columns, model
            rows = NarwhalsType(rows).to_polars().lazy().collect()
            X, X_rows = _matrix(rows)
            if model is None:
                #   Fit once, also when a unit's members are drawn in turn
                columns = X.columns
                (y,) = prepare(donors.select(impute_var))
                model = own_model.fitted(
                    imputer, X, y[impute_var], donors[self.weight] if self.weight != "" else None
                )
            X_rows = X_rows.with_columns(
                pl.lit(0).alias(c) for c in columns if c not in X_rows.columns
            ).select(columns)
            drawn = own_model.predicted(model, X_rows, impute_var, dtype)
            if dtype in (pl.String, pl.Categorical, pl.Enum):
                drawn = drawn.cast(dtype)
            return nw_rows.from_polars(rows.with_columns(drawn))

        df, df_impute = self._draw_rounds(
            df=df,
            df_impute=df_impute,
            draw=_draw,
            predict=lambda rows: rows,
            merge_list=impute_var,
            keep_vars=keep_vars,
        )
        self._post_impute_statistics(df_model=df_model, df_impute=df_impute, donate_vars=None)
        return df

    def hotdeck(self, df: IntoFrameT | None = None) -> IntoFrameT:
        """
        Perform hot deck imputation.

        Manages arrays of donor values and sequentially assigns them
            to recipients within matching cells.

        Parameters
        ----------
        df : IntoFrameT | None, optional
            Input dataframe, uses self.df if None

        Returns
        -------
        IntoFrameT
            Dataframe with hot deck imputed values
        """
        if df is None:
            df = self.df

        self.logging.info("     Imputation using hot deck")
        #   Vars to keep
        keep_vars = []
        #   Vars to donate
        donate_vars = [self.variable.impute_var]

        #   Keep the merge keys
        keep_vars.extend(self.index)

        #   Keep the variable to be imputed
        keep_vars.append(self.variable.impute_var)

        #   Keep any additional variables to be imputed

        if len(self.variable.parameters["donate_list"]) > 0:
            keep_vars.extend(self.variable.parameters["donate_list"])
            donate_vars.extend(self.variable.parameters["donate_list"])

        #   Model variables
        for modeli in self.variable.parameters["model_list"]:
            keep_vars.extend(modeli)

        if len(self.variable.By) > 0:
            keep_vars.extend(self.variable.By)

        #   Donor selection weight (see _hotdeck_donor_keys), and the
        #       SRMI's survey weight for _post_impute_statistics - a
        #       different column whenever bootstrap is enabled (see
        #       regression()'s identical distinction)
        if self.weight != "":
            keep_vars.append(self.weight)
        if (
            self.original_variable.weight != ""
            and self.original_variable.weight not in keep_vars
        ):
            keep_vars.append(self.original_variable.weight)

        #   Dedupe preserving order - list(set(...)) would reorder based
        #   on Python's per-process string hash randomization, silently
        #   breaking determinism/replicability across runs even with a
        #   fixed seed (this feeds the model's own predictor column
        #   order).
        donate_vars = list(dict.fromkeys(donate_vars))
        keep_vars = list(dict.fromkeys(keep_vars))

        df_donors = self.df_model(df=df, keep_vars=keep_vars, drop_imputed=True)
        df_recipients = self.df_impute(df=df, keep_vars=keep_vars)

        if safe_height(df_recipients) == 0:
            self.logging.info("No rows to impute")
            return df
        nToMatch = safe_height(df_recipients)

        #   Is there a by?, if so, fall back to it lastby
        all_models_pre = self.variable.parameters["model_list"].copy()

        #   Remove any duplicates
        all_models = []
        for modi in all_models_pre:
            modi.sort()

            if modi not in all_models:
                all_models.append(modi)

        if len(self.variable.By) > 0:
            all_models.append([])

        for modeli in all_models:
            modeli = modeli.copy()
            if safe_height(df_recipients) > 0:
                #   Add the by group to the model, if needed
                if len(self.variable.By) > 0:
                    modeli.extend(self.variable.By)

                self.current_by = modeli
                self.logging.info(f"     Matching on: {modeli}")

                [df_matched, df_recipients] = self._hotdeck_random(
                    df_donors=df_donors,
                    df_recipients=df_recipients,
                    donate_vars=donate_vars,
                    model=modeli,
                )

                df = self._apply_hotdeck_statmatch_result(
                    df=df,
                    df_donors=df_donors,
                    df_matched=df_matched,
                    donate_vars=donate_vars,
                    nToMatch=nToMatch,
                )

        #   Whoever's still unmatched after every model_list level (including
        #       every dropped-down sequential_drop level) gets matched fully
        #       at random, with a warning, instead of staying unmatched.
        df = self._match_remaining_at_random(
            df=df,
            df_donors=df_donors,
            df_recipients=df_recipients,
            donate_vars=donate_vars,
            nToMatch=nToMatch,
            match_fn=self._hotdeck_random,
        )

        #   Done - return the dataframe
        return df

    def multinomial(self, df: IntoFrameT | None = None) -> IntoFrameT:
        """
        Perform multinomial (unordered categorical, 3+ levels) imputation.

        A hot deck where the cells are the leaves of a
        RandomForestClassifier's trees: each recipient gets one tree, at
        random, and a donor from its leaf in that tree, drawn in
        proportion to the weight (see RandomTreeHotDeck in
        utilities/leaf_donor_matching.py). The trees are fit a few at a
        time and not kept: each one has a number for every category at
        every node, which is gigabytes for a forest with hundreds of
        categories. Genuinely
        different machinery from regression()/RandomForest() etc. - this
        is classification with donor selection driven by tree structure,
        not a scalar yhat with PMM/knearest matching.

        Parameters
        ----------
        df : IntoFrameT | None, optional
            Input dataframe, uses self.df if None

        Returns
        -------
        IntoFrameT
            Dataframe with multinomial-imputed values
        """
        self.logging.info("     Imputation using Multinomial")
        return self._forest_hot_deck(self.df if df is None else df)

    def _forest_hot_deck(self, df: IntoFrameT, categories: list | None = None) -> IntoFrameT:
        """
        multinomial(), and ordered_categorical() with its categories from
        lowest to highest: the trees then predict whether it's at least each
        one of them, so they separate the lowest from the highest before
        neighbors. (The Gini impurity, averaged over those y/n's, is the
        ranked probability score.)
        """
        #   Predictors can be either form of model= - a plain column list
        #       or an R-style formula string. _build_model_matrix makes
        #       numeric columns of either, one-hot-encoding text and C(...)
        #       terms. A category stored as a number needs C(...). Nothing
        #       about RandomForestClassifier needs the list form
        #       specifically - it just needs a numeric matrix, exactly
        #       like RandomForestRegressor already gets via either form.
        [fb, _, model_vars] = self.variable.process_model(df)
        keep_vars = list(model_vars) + self.index

        donate_vars = [self.variable.impute_var]
        donate_list = self.variable.parameters.get("donate_list", [])
        if len(donate_list) > 0:
            donate_vars.extend(donate_list)

        donate_by = self.variable.parameters.get("donate_by", [])
        group_levels = group_columns(self.variable.parameters.get("group_levels"))

        avoid = [self.variable.parameters[AVOID]] if self.variable.parameters.get(AVOID) else []

        for vari in donate_vars + donate_by + group_levels + avoid:
            if vari not in keep_vars:
                keep_vars.append(vari)

        if self.weight != "" and self.weight not in keep_vars:
            keep_vars.append(self.weight)

        #   self.weight (used for sample_weight, above) and
        #       self.original_variable.weight (the SRMI's survey
        #       weight, read only by _post_impute_statistics's
        #       descriptive display below) are DIFFERENT columns whenever
        #       bootstrap is enabled - see regression()'s identical
        #       distinction. Both need to already be present, or
        #       _post_impute_statistics fails looking for a column that
        #       was never fetched.
        if (
            self.original_variable.weight != ""
            and self.original_variable.weight not in keep_vars
        ):
            keep_vars.append(self.original_variable.weight)

        df_model = self.df_model(df=df, keep_vars=keep_vars)
        df_impute = self.df_impute(df=df, keep_vars=keep_vars)

        if safe_height(df_impute) == 0:
            self.logging.info("No rows to impute")
            return df

        nw_model_type = NarwhalsType(df_model)
        nw_impute_type = NarwhalsType(df_impute)
        df_model_pl = nw_model_type.to_polars().lazy().collect()

        random_share = self.variable.parameters.get("random_share", 1.0)
        if random_share < 1:
            self.logging.info(f"     Using a {random_share} subsample")
            df_model_pl = df_model_pl.sample(
                fraction=random_share, seed=generate_seed()
            )

        n_recipients = safe_height(df_impute)
        self._start_group_effects(df_impute)

        def _draw(rows):
            """A forest for each round, with its share of the trees: they're too large to keep them all."""
            rows = NarwhalsType(rows).to_polars().lazy().collect()
            df_model_mm, df_impute_mm, vars_rhs = self._build_model_matrix(
                df_model=df_model_pl,
                df_impute=rows,
                formula=fb.formula,
            )

            #   Row position 0..n-1, assigned AFTER any random_share subsample
            #       above (not before) so it stays aligned with X_model/
            #       donor_leaves below, which are built from this same,
            #       possibly-subsampled frame. df_model_mm/df_impute_mm's rows
            #       stay in the same order as df_model_pl/rows' -
            #       _build_model_matrix only selects/transforms columns.
            donors = df_model_pl.with_row_index(name="___row_pos___")
            rows = rows.with_row_index(name="___row_pos___")

            X_model, X_impute = _matrix_32_bit(df_model_mm), _matrix_32_bit(df_impute_mm)
            del df_model_mm, df_impute_mm
            if categories is None:
                y_model = donors[self.variable.impute_var].to_numpy()
            else:
                self._check_categories(donors, categories)
                y_model = _at_least(self._category_ranks(donors, categories))

            weight = donors[self.weight].to_numpy() if self.weight != "" else None
            hot_deck = self._random_tree_hot_deck
            if self.variable.parameters.get("steps"):
                hot_deck = self._hot_deck_in_steps
            matched_donor_idx = hot_deck(
                X_model=X_model,
                y_model=y_model,
                X_impute=X_impute,
                weight=weight,
                df_model_pl=donors,
                df_impute_pl=rows,
                donate_by=donate_by,
                share_of_trees=rows.height / n_recipients,
            )

            df_donated = self._leaf_gather_donations(
                df_model_pl=donors,
                matched_donor_idx=matched_donor_idx,
                donate_vars=donate_vars,
            )

            #   _post_impute_statistics (below) weights its donors-vs-imputed
            #       stats by the SRMI's survey weight (not the bootstrap's
            #       self.weight), so both frames need it: carry the RECIPIENT's
            #       own weight through (not the donor's).
            impute_extra_cols = (
                [self.original_variable.weight]
                if self.original_variable.weight != ""
                else []
            )
            drawn = pl.concat(
                [rows.select(self.index + impute_extra_cols), df_donated],
                how="horizontal",
            )
            return nw_impute_type.from_polars(drawn)

        df, df_drawn = self._draw_rounds(
            df=df,
            df_impute=df_impute,
            draw=_draw,
            predict=lambda rows: rows,
            merge_list=donate_vars,
            keep_vars=keep_vars,
        )
        df_impute_matched = NarwhalsType(df_drawn).to_polars().lazy().collect()

        stats_model_cols = list(donate_vars) + self.index
        if (
            self.original_variable.weight != ""
            and self.original_variable.weight not in stats_model_cols
        ):
            stats_model_cols.append(self.original_variable.weight)

        #   (the ranks of an ordered one can be averaged)
        df_model_stats, df_impute_stats = df_model_pl.select(stats_model_cols), df_impute_matched
        if categories is not None:
            df_model_stats, df_impute_stats = [
                frame.with_columns(self._category_ranks(frame, categories))
                for frame in (df_model_stats, df_impute_stats)
            ]
        self._post_impute_statistics(
            df_model=nw_model_type.from_polars(df_model_stats),
            df_impute=nw_impute_type.from_polars(df_impute_stats),
            donate_vars=donate_vars,
        )

        return df

    def ordered_categorical(self, df: IntoFrameT | None = None) -> IntoFrameT:
        """
        Perform ordered-categorical imputation.

        By default, multinomial()'s hot deck on the leaves of a forest, with
        trees that use the order (see _forest_hot_deck). With error=pmm or
        leaf, _match_on_average_rank().

        Parameters
        ----------
        df : IntoFrameT | None, optional
            Input dataframe, uses self.df if None

        Returns
        -------
        IntoFrameT
            Dataframe with ordered-categorical-imputed values
        """
        if df is None:
            df = self.df

        self.logging.info("     Imputation using OrderedCategorical")
        if self.variable.parameters.get("error") is None:
            return self._forest_hot_deck(df, categories=self.variable.parameters["categories"])
        return self._match_on_average_rank(df)

    def _category_ranks(self, df: pl.DataFrame, categories: list) -> pl.Series:
        """impute_var as numbers: 0 for the lowest category, 1 for the next, ..."""
        ranks = {category: float(i) for i, category in enumerate(categories)}
        return df[self.variable.impute_var].replace_strict(ranks, return_dtype=pl.Float64)

    def _check_categories(self, df_model: pl.DataFrame, categories: list) -> None:
        """Every observed category has to be in the list."""
        observed = set(df_model[self.variable.impute_var].drop_nulls().unique().to_list())
        unknown = observed - set(categories)
        if unknown:
            message = (
                f"{self.variable.impute_var}: OrderedCategorical's "
                f"categories={categories} doesn't cover observed "
                f"value(s) {sorted(unknown, key=str)} - every observed "
                f"category must appear in categories (lowest/coarsest to "
                f"highest/finest)."
            )
            self.logging.error(message)
            raise ValueError(message)

    def _match_on_average_rank(self, df: IntoFrameT) -> IntoFrameT:
        """
        ordered_categorical() with error=pmm or leaf: predict the average of
        the categories' ranks (0, 1, 2, ...) with a mean-regression
        estimator, and take the category of a donor with a similar
        prediction (pmm) or in the same leaves (leaf). group_levels adds
        each group's effects as predictors, as in the hot deck.

        For pmm, each donor is predicted by a model that wasn't fit on it,
        as for RandomForest()/XGBoost(): predictions of the rows a model was
        fit on are closer to their own category than a recipient's can be,
        so recipients would be matched to the wrong donors.
        """
        categories = self.variable.parameters["categories"]

        [fb, _, model_vars] = self.variable.process_model(df)
        keep_vars = list(model_vars) + self.index

        donate_vars = [self.variable.impute_var]
        donate_list = self.variable.parameters.get("donate_list", [])
        if len(donate_list) > 0:
            donate_vars.extend(donate_list)

        donate_by = self.variable.parameters.get("donate_by", [])

        for vari in donate_vars + donate_by + group_columns(self.variable.parameters.get("group_levels")):
            if vari not in keep_vars:
                keep_vars.append(vari)

        categorical_feature = self.variable.parameters.get("categorical_feature")
        if categorical_feature:
            for vari in categorical_feature:
                if vari not in keep_vars:
                    keep_vars.append(vari)

        if self.weight != "" and self.weight not in keep_vars:
            keep_vars.append(self.weight)

        #   self.weight (used for sample_weight, below) and
        #       self.original_variable.weight (the SRMI's survey
        #       weight, read only by _post_impute_statistics's
        #       descriptive display) are DIFFERENT columns whenever
        #       bootstrap is enabled - see regression()'s identical
        #       distinction.
        if (
            self.original_variable.weight != ""
            and self.original_variable.weight not in keep_vars
        ):
            keep_vars.append(self.original_variable.weight)

        df_model = self.df_model(df=df, keep_vars=keep_vars)
        df_impute = self.df_impute(df=df, keep_vars=keep_vars)

        if safe_height(df_impute) == 0:
            self.logging.info("No rows to impute")
            return df

        nw_model_type = NarwhalsType(df_model)
        nw_impute_type = NarwhalsType(df_impute)
        df_model_pl = nw_model_type.to_polars().lazy().collect()

        self._check_categories(df_model_pl, categories)

        random_share = self.variable.parameters.get("random_share", 1.0)
        if random_share < 1:
            self.logging.info(f"     Using a {random_share} subsample")
            df_model_pl = df_model_pl.sample(
                fraction=random_share, seed=generate_seed()
            )

        #   The numeric rank proxy is what the regression estimator
        #       actually fits against/predicts - the real category
        #       column (still present, untouched) is what donation
        #       copies below, so the imputed value is always a genuinely
        #       observed category, never an interpolated rank.
        rank_col = "___ordinal_rank___"
        df_model_pl = df_model_pl.with_columns(
            self._category_ranks(df_model_pl, categories).alias(rank_col)
        )

        self._start_group_effects(df_impute)
        columns = None

        def _matrices(rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
            """The donors' and these recipients' predictors, with the columns the model was fit with."""
            X_model, X_rows, _ = self._build_model_matrix(df_model=df_model_pl, df_impute=rows, formula=fb.formula)
            prepare_data = self.variable.parameters.get("estimator_prepare_data")
            if prepare_data is not None:
                X_model, X_rows = prepare_data(X_model, X_rows)
            at_least = _at_least(df_model_pl[rank_col])
            effects = self._group_effect_predictors(df_model_pl, rows, at_least, RandomNumberGenerator())
            for i, (effects_model, effects_rows) in enumerate(effects):
                names = [f"___group_effect_{i}_{j}___" for j in range(effects_model.shape[1])]
                X_model = X_model.with_columns(pl.from_numpy(effects_model, schema=names))
                X_rows = X_rows.with_columns(pl.from_numpy(effects_rows, schema=names))
            if columns is not None:
                X_rows = X_rows.with_columns(pl.lit(0).alias(c) for c in columns if c not in X_rows.columns).select(columns)
            return X_model, X_rows

        df_impute_pl = nw_impute_type.to_polars().lazy().collect()
        df_model_mm, df_impute_mm = _matrices(df_impute_pl)
        columns = df_model_mm.columns

        model_factory = self.variable.parameters["estimator"]
        model = model_factory()

        fit_kwargs = {}
        if self.weight != "":
            fit_kwargs["sample_weight"] = df_model_pl[self.weight]

        model.fit(X=df_model_mm, y=df_model_pl[rank_col], **fit_kwargs)

        errordraw = self.variable.parameters.get("error", Parameters.ErrorDraw.pmm)

        def _predict(fitted, X):
            return np.asarray(fitted.predict(X), dtype=float).ravel()

        cv_folds = self.variable.parameters.get("cv_folds")
        oob = getattr(model, "oob_prediction_", None)
        if cv_folds is None and oob is None:
            cv_folds = "auto"
        if errordraw == Parameters.ErrorDraw.leaf:
            #   (only for a group without a donor in the recipient's leaves)
            cv_folds = 0
        cross_fit = None
        cv_folds = fold_count(cv_folds or 0, df_model, self.variable.impute_var)
        if cv_folds > 1:
            self.logging.info(f"     cv_folds={cv_folds}: predictions from {cv_folds} fold models")

            def _fit_fold(train_mask):
                rows = df_model_pl.filter(train_mask)
                weights = {"sample_weight": rows[self.weight]} if self.weight != "" else {}
                fold_model = model_factory()
                fold_model.fit(X=df_model_mm.filter(train_mask), y=rows[rank_col], **weights)
                return fold_model

            cross_fit = CrossFit(cv_folds, df_model_pl.height, df_impute, self.index)
            predict_rank_model, predict_rank_impute = cross_fit.fit(
                _fit_fold,
                lambda m, mask: _predict(m, df_model_mm.filter(mask)),
                lambda m, mask: _predict(m, df_impute_mm.filter(mask)),
            )
        else:
            predict_rank_model = _predict(model, df_model_mm) if oob is None else np.asarray(oob, dtype=float).ravel()
            predict_rank_impute = _predict(model, df_impute_mm)
        if cv_folds > 1 or oob is not None:
            predict_rank_model = self._average_over_tied_rows(predict_rank_model, df_model_mm)

        df_model_pl = df_model_pl.with_columns(pl.Series("___prediction", predict_rank_model))
        df_impute = nw_impute_type.from_polars(df_impute_pl.with_columns(pl.Series("___prediction", predict_rank_impute)))
        if errordraw == Parameters.ErrorDraw.leaf:
            self.logging.info("     Extracting leaf indices for leaf-based donor matching")
            donor_leaves = extract_leaf_indices(model, df_model_mm)
        df_model_mm = df_impute_mm = None

        def _predict_rows(rows):
            """The members of a group who are drawn after the first one, with what was drawn for the others."""
            rows = NarwhalsType(rows).to_polars().lazy().collect()
            if cross_fit is not None:
                prediction = cross_fit.predict_rows(rows, lambda m, some: _predict(m, _matrices(some)[1]))
            else:
                prediction = _predict(model, _matrices(rows)[1])
            return nw_impute_type.from_polars(rows.with_columns(pl.Series("___prediction", prediction)))

        def _draw(rows):
            rows = NarwhalsType(rows).to_polars().lazy().collect()
            if errordraw == Parameters.ErrorDraw.leaf:
                recipient_leaves = extract_leaf_indices(model, _matrices(rows)[1])

                matched_donor_idx = self._leaf_match_donor_positions(
                    donor_leaves=donor_leaves,
                    recipient_leaves=recipient_leaves,
                    df_model_pl=df_model_pl,
                    df_impute_pl=rows,
                    donate_by=donate_by,
                    match_values_model=np.asarray(predict_rank_model, dtype=float),
                    match_values_impute=rows["___prediction"].to_numpy(),
                )
                df_donated = self._leaf_gather_donations(
                    df_model_pl=df_model_pl,
                    matched_donor_idx=matched_donor_idx,
                    donate_vars=donate_vars,
                )
                impute_extra_cols = (
                    [self.original_variable.weight]
                    if self.original_variable.weight != ""
                    else []
                )
                drawn = pl.concat(
                    [rows.select(self.index + impute_extra_cols), df_donated],
                    how="horizontal",
                )
            else:
                #   pmm - knearest on the predicted rank, the same mechanism
                #       plain Regression()/RandomForest() use, just matched
                #       on the rank proxy instead of impute_var directly.
                knearest = self.variable.parameters.get("knearest", 10)
                return self._find_nearest_neighbor_by(
                    df_model=nw_model_type.from_polars(df_model_pl),
                    df_impute=nw_impute_type.from_polars(rows),
                    knearest=knearest,
                    match_on=["___prediction"],
                    donate_vars=donate_vars,
                    donate_by=donate_by,
                )
            return nw_impute_type.from_polars(drawn)

        df, df_drawn = self._draw_rounds(
            df=df,
            df_impute=df_impute,
            draw=_draw,
            predict=_predict_rows,
            merge_list=donate_vars,
            keep_vars=keep_vars,
        )
        df_impute_matched = NarwhalsType(df_drawn).to_polars().lazy().collect()

        stats_model_cols = list(donate_vars) + self.index
        if (
            self.original_variable.weight != ""
            and self.original_variable.weight not in stats_model_cols
        ):
            stats_model_cols.append(self.original_variable.weight)

        #   The statistics are of the ranks: categories can't be averaged
        df_model_stats = df_model_pl.select(stats_model_cols)
        df_model_stats = df_model_stats.with_columns(self._category_ranks(df_model_stats, categories))
        df_impute_stats = df_impute_matched.with_columns(self._category_ranks(df_impute_matched, categories))

        self._post_impute_statistics(
            df_model=nw_model_type.from_polars(df_model_stats),
            df_impute=nw_impute_type.from_polars(df_impute_stats),
            donate_vars=donate_vars,
        )

        return df

    def two_sample_regression(self, df: IntoFrameT | None = None) -> IntoFrameT:
        """
        Perform two-sample regression imputation.

        Fits an OLS/Logit regression on the model (donor) sample, bins the
        predicted yhat into percentile groups, and imputes by drawing from
        the EMPIRICAL distribution of impute_var within each bin - a
        bin-level P(y=1) + Bernoulli draw for is_boolean=True, or a
        bin-level empirical quantile distribution (interpolated via
        _draw_interpolated_percentiles/DrawFromQuantileVectors) for
        continuous impute_var. Unlike pmm/leaf, nothing is ever donated
        from one recipient row to another - every draw is built from the
        model sample's own aggregated, per-bin distribution. See
        Parameters.TwoSampleRegression() for the full parameter list.

        When load_from_save=True, this skips fitting entirely and imputes
        purely from a previously persisted model (path_load) - the model
        sample doesn't need to be present in this run at all. That's the
        actual "two-sample" use case this modeltype is named for: fit
        once against sample A (path_save), then impute a genuinely
        separate sample B in a later run that never has sample A in
        memory - e.g. two disjoint survey/administrative extracts that
        can't be merged in the same process for confidentiality reasons.
        The persisted model is plain CSV/JSON files in a variable-specific
        folder (see _two_sample_save/_two_sample_load) - never pickle,
        which isn't reliably portable across machines/environments/
        library versions, and never a bundled archive either, so every
        file can be opened directly without an extraction step.

        Parameters
        ----------
        df : IntoFrameT | None, optional
            Input dataframe, uses self.df if None

        Returns
        -------
        IntoFrameT
            Dataframe with two-sample-regression-imputed values
        """
        if df is None:
            df = self.df

        params = self.variable.parameters
        load_from_save = params.get("load_from_save", False)
        path_save = params.get("path_save", "")
        path_load = params.get("path_load", "") or path_save

        self.logging.info(
            f"     Imputation using TwoSampleRegression "
            f"(load_from_save={load_from_save})"
        )

        if load_from_save:
            saved = self._two_sample_load(path_load)
            predictors = saved["predictors"]
            categories = saved["categories"]
            bin_by = saved["bin_by"]
            #   No model sample in this run at all - just predictors +
            #       impute_var (still needed as a column, even though
            #       it's presumably all-null in this recipient-only
            #       sample) + index/bin_by.
            keep_vars = list(predictors) + [self.variable.impute_var]
        else:
            saved = None
            [_, _, model_vars] = self.variable.process_model(df)
            #   process_model()'s model_vars always includes impute_var
            #       itself (the LHS) alongside the real predictors - keep
            #       that combined list for keep_vars below, but predictors
            #       (used to .select() an X matrix to fit/predict on)
            #       needs impute_var excluded.
            predictors = [v for v in model_vars if v != self.variable.impute_var]
            bin_by = params["bin_by"]
            keep_vars = list(model_vars)

        keep_vars = list(dict.fromkeys(keep_vars + self.index + bin_by))
        if self.weight != "" and self.weight not in keep_vars:
            keep_vars.append(self.weight)
        if (
            self.original_variable.weight != ""
            and self.original_variable.weight not in keep_vars
        ):
            keep_vars.append(self.original_variable.weight)

        df_impute = self.df_impute(df=df, keep_vars=keep_vars)
        nw_impute_type = NarwhalsType(df_impute)

        if safe_height(df_impute) == 0:
            self.logging.info("No rows to impute")
            return df

        df_impute_pl = nw_impute_type.to_polars().lazy().collect()

        if load_from_save:
            is_boolean = saved["is_boolean"]
            draw_error = saved["draw_error"]
            continuous_qtiles_y_cuts = saved["continuous_qtiles_y_cuts"]
            cuts = saved["cuts"]
            df_distribution = saved["distribution"]

            self._two_sample_check_categories(
                df_impute_pl, predictors, categories, saved["categories_left_out"], in_other_file=True
            )
            predict_impute = self._two_sample_predict(
                df_pl=df_impute_pl,
                predictors=predictors,
                categories=categories,
                df_betas=saved["betas"],
                regmodel=saved["model"],
            )
            df_impute_pl = df_impute_pl.with_columns(
                pl.Series("___prediction", predict_impute)
            )
            df_impute_pl = self._two_sample_apply_bins(df_impute_pl, cuts)

            nw_model_type = nw_impute_type
            df_model_pl = df_impute_pl.head(0)
        else:
            is_boolean = params["is_boolean"]
            draw_error = params["draw_error"] and not is_boolean
            continuous_qtiles_y_cuts = params["continuous_qtiles_y_cuts"]
            regmodel = params["model"]
            min_n_x_var = params["min_n_x_var"]
            random_share = params["random_share"]

            df_model = self.df_model(df=df, keep_vars=keep_vars)
            nw_model_type = NarwhalsType(df_model)

            if safe_height(df_model) == 0:
                message = (
                    f"{self.variable.impute_var}: TwoSampleRegression has "
                    f"no model-sample rows to fit on (and load_from_save "
                    f"is False) - nothing to fit."
                )
                self.logging.error(message)
                raise ValueError(message)

            df_model_pl = nw_model_type.to_polars().lazy().collect()

            if random_share < 1:
                self.logging.info(f"     Using a {random_share} subsample")
                df_model_pl = df_model_pl.sample(
                    fraction=random_share, seed=generate_seed()
                )

            categories, categories_left_out = {}, []
            for vari in self._text_predictors(df_model_pl) if type(self.variable.model) is list else []:
                categories[vari], left_out = category_effects.find_categories(df_model_pl[vari], min_n_x_var)
                if left_out:
                    categories_left_out.append(vari)
            self._two_sample_check_categories(df_impute_pl, predictors, categories, categories_left_out)

            if min_n_x_var:
                kept = self._two_sample_min_n_x_var(
                    df_model_pl=df_model_pl,
                    predictors=[v for v in predictors if v not in categories],
                    min_n_x_var=min_n_x_var,
                )
                predictors = [v for v in predictors if v in kept or v in categories]

            (df_betas, predict_model, predict_impute) = self._two_sample_fit(
                df_model_pl=df_model_pl,
                df_impute_pl=df_impute_pl,
                predictors=predictors,
                categories=categories,
                regmodel=regmodel,
            )
            df_model_pl = df_model_pl.with_columns(
                pl.Series("___prediction", predict_model)
            )
            df_impute_pl = df_impute_pl.with_columns(
                pl.Series("___prediction", predict_impute)
            )

            r_2 = (
                df_model_pl.select(
                    pl.corr(self.variable.impute_var, "___prediction")
                ).item(0, 0)
                ** 2
            )
            self.logging.info(f"R2 = {r_2:0.4f}")
            print_longer_table(drb_round_table(df_betas), logging=self.logging)

            round_digits = params["round_impute_var_digits"]
            cuts = self._two_sample_cuts(
                df_model_pl=df_model_pl,
                bins=params["bins"],
                percentile_cuts=params["percentile_cuts"],
                path_save=path_save,
                save_percentile_cuts=params["save_percentile_cuts"],
                round_digits=round_digits,
            )
            df_model_pl = self._two_sample_apply_bins(df_model_pl, cuts)
            df_impute_pl = self._two_sample_apply_bins(df_impute_pl, cuts)

            save_disclosure_support = (
                params["save_disclosure_support"] and path_save != ""
            )

            if is_boolean:
                df_distribution = self._two_sample_distribution_boolean(
                    df_model_pl=df_model_pl,
                    bin_by=bin_by,
                    include_n=save_disclosure_support,
                )
            else:
                y_col = self.variable.impute_var
                df_model_for_distribution = df_model_pl
                if draw_error:
                    y_col = "___error___"
                    df_model_for_distribution = df_model_pl.with_columns(
                        (
                            pl.col("___prediction") - pl.col(self.variable.impute_var)
                        ).alias(y_col)
                    )
                stats = self._two_sample_quantile_stat_names(continuous_qtiles_y_cuts)
                df_distribution = self._two_sample_build_distribution(
                    df_model_pl=df_model_for_distribution.filter(
                        pl.col(self.variable.impute_var).is_not_null()
                    ),
                    y_col=y_col,
                    stats=stats,
                    bin_by=bin_by,
                    interpolate_by_bin=params["continuous_qtiles_interpolate_by_bin"],
                    include_n=save_disclosure_support,
                )

            #   Pull the raw record count per cell (if requested) out
            #       before anything else touches df_distribution - it's
            #       an audit-only count, not a value to draw from or to
            #       run through drb_round_table's value-rounding below.
            bin_counts = None
            if "n" in df_distribution.columns:
                bin_counts = df_distribution.select(bin_by + ["___prediction_cat", "n"])
                df_distribution = df_distribution.drop("n")

            if round_digits > 0:
                dist_value_cols = [
                    c
                    for c in df_distribution.columns
                    if c not in (bin_by + ["___prediction_cat"])
                ]
                df_distribution = drb_round_table(
                    df_distribution, columns=dist_value_cols, digits=round_digits
                )

            n_at_cuts = None
            if save_disclosure_support:
                pooled_predictions = pl.concat(
                    [
                        df_model_pl.select("___prediction"),
                        df_impute_pl.select("___prediction"),
                    ],
                    how="vertical",
                )
                n_at_cuts = self._two_sample_n_at_cuts(
                    predictions_pl=pooled_predictions,
                    cuts=cuts,
                    round_digits=round_digits,
                )

            if path_save != "":
                self._two_sample_save(
                    path_save=path_save,
                    predictors=predictors,
                    categories=categories,
                    categories_left_out=categories_left_out,
                    df_betas=df_betas,
                    regmodel=regmodel,
                    cuts=cuts,
                    df_distribution=df_distribution,
                    bin_by=bin_by,
                    is_boolean=is_boolean,
                    draw_error=draw_error,
                    continuous_qtiles_y_cuts=continuous_qtiles_y_cuts,
                    bin_counts=bin_counts,
                    n_at_cuts=n_at_cuts,
                )

        donate_vars = [self.variable.impute_var]
        rng = RandomNumberGenerator()

        if is_boolean:
            df_impute_pl = df_impute_pl.join(
                df_distribution, on=bin_by + ["___prediction_cat"], how="left", maintain_order="left"
            )
            draw = rng.uniform(low=0, high=1, size=safe_height(df_impute_pl))
            df_impute_pl = df_impute_pl.with_columns(
                (pl.Series("___draw___", draw) <= pl.col("p_hat")).alias(
                    self.variable.impute_var
                )
            )
        else:
            q_cols = self._two_sample_quantile_stat_names(continuous_qtiles_y_cuts)
            df_impute_pl = df_impute_pl.join(
                df_distribution, on=bin_by + ["___prediction_cat"], how="left", maintain_order="left"
            )
            [_, draw_values] = self._draw_interpolated_percentiles(
                df=df_impute_pl.select(q_cols), percentiles=continuous_qtiles_y_cuts
            )
            #   _draw_interpolated_percentiles's return isn't guaranteed
            #       eager - collect before concatenating column-wise
            #       (row-order aligned, since it was built row-for-row
            #       from df_impute_pl.select(q_cols) above) rather than
            #       bracket-indexing it directly, which raises on a
            #       LazyFrame.
            draw_nw = nw.from_native(draw_values).lazy().collect()
            draw_col = draw_nw.collect_schema().names()[0]
            draw_pl = draw_nw.rename({draw_col: "___y_draw___"}).to_native()
            df_impute_pl = pl.concat([df_impute_pl, draw_pl], how="horizontal")

            if draw_error:
                df_impute_pl = df_impute_pl.with_columns(
                    (pl.col("___prediction") + pl.col("___y_draw___")).alias(
                        self.variable.impute_var
                    )
                )
            else:
                df_impute_pl = df_impute_pl.with_columns(
                    pl.col("___y_draw___").alias(self.variable.impute_var)
                )
            df_impute_pl = df_impute_pl.drop("___y_draw___")

        self._post_impute_statistics(
            df_model=nw_model_type.from_polars(df_model_pl),
            df_impute=nw_impute_type.from_polars(df_impute_pl),
            donate_vars=donate_vars,
        )
        df = self._merge_imputes_to_df(
            df_imputed=nw_impute_type.from_polars(df_impute_pl),
            df=df,
            merge_list=donate_vars,
        )

        return df

    def _warn(self, message: str) -> None:
        """
        Log a warning and record it, so SRMI can replay it at the end of the
        run and SRMI.warnings() can return it - for anything the user should
        see without reading the per-variable logs (data problems, fallbacks,
        non-convergence), not routine progress.
        """
        self.logging.warning(message)
        self.warning_records.append(message.strip())

    def _group_effect_predictors(
        self, df_model_pl: pl.DataFrame, df_impute_pl: pl.DataFrame, y_model: np.ndarray, rng: np.random.Generator,
        which: tuple = (),
    ) -> list[tuple[np.ndarray, np.ndarray]]:  # fmt: skip
        """
        The donors' and recipients' group effects for a category's model, for each set in group_levels. They only
        depend on the donors, so each model's (which) are estimated once, for the groups of every recipient, and
        not again in each within-unit round.
        """
        found = []
        for levels in group_sets(self.variable.parameters.get("group_levels")):
            key = (which, *levels)
            if key not in self._group_effects:
                groups = self._recipient_groups.select(levels).unique(maintain_order=True)
                of_donors, of_groups = group_effects(df_model_pl, groups, levels, y_model, rng)
                self._group_effects[key] = of_donors, groups.with_row_index("___group___"), of_groups
                self.logging.info(
                    f"     group_levels, {describe(levels)}: {of_donors.shape[1]} effect(s) of each group as predictors"
                )
            of_donors, groups, of_groups = self._group_effects[key]
            rows = (
                df_impute_pl.select(levels)
                .with_row_index("___row___")
                .join(groups, on=levels, how="left", nulls_equal=True)
                .sort("___row___")["___group___"]
            )
            found.append((of_donors, of_groups[rows.to_numpy()]))
        return found

    def _start_group_effects(self, df_impute: IntoFrameT) -> None:
        self._group_effects = {}
        levels = group_columns(self.variable.parameters.get("group_levels"))
        self._recipient_groups = nw.from_native(df_impute).lazy().select(levels).collect().to_polars()

    def _random_tree_hot_deck(
        self,
        X_model: np.ndarray,
        y_model: np.ndarray,
        X_impute: np.ndarray,
        weight: np.ndarray | None,
        df_model_pl: pl.DataFrame,
        df_impute_pl: pl.DataFrame,
        donate_by: list[str],
        share_of_trees: float = 1,
        which: tuple = (),
    ) -> np.ndarray:
        """
        multinomial()'s donors: the row position in X_model of the donor for
        each row of X_impute (see RandomTreeHotDeck). The forest is fit as
        many trees at a time as there are CPUs, which gives the same trees
        as fitting it all at once. share_of_trees: when these are only some of
        the recipients, so that there are as many for each tree. which: the
        step's model, for _group_effect_predictors().
        """
        from joblib import effective_n_jobs
        from sklearn.utils import check_random_state

        donor_groups = recipient_groups = None
        if donate_by:
            self.logging.info(f"     Matching donors within groups: {donate_by}")
            self._check_groups_have_donors(df_model_pl, df_impute_pl, donate_by)
            donor_groups, recipient_groups, _ = group_codes(
                df_model_pl.select(donate_by), df_impute_pl.select(donate_by)
            )

        rng = RandomNumberGenerator()
        effects = self._group_effect_predictors(df_model_pl, df_impute_pl, y_model, rng, which)
        for effects_model, effects_impute in effects:
            X_model = np.column_stack([X_model, effects_model.astype(np.float32)])
            X_impute = np.column_stack([X_impute, effects_impute.astype(np.float32)])

        weight_donors = np.ones(len(y_model)) if weight is None else weight
        donor_values = avoid = None
        if self.variable.parameters.get(AVOID):
            donor_values, avoid = _values_to_avoid(
                df_model_pl[self.variable.impute_var], df_impute_pl[self.variable.parameters[AVOID]]
            )
        hot_deck = RandomTreeHotDeck(
            weight=weight_donors,
            n_recipients=X_impute.shape[0],
            rng=rng,
            donor_groups=donor_groups,
            recipient_groups=recipient_groups,
            donor_values=donor_values,
            avoid=avoid,
        )

        settings = random_forest_classifier(
            multinomial_forest_parameters(
                self.variable.parameters.get("parameters") or {}, n_donors=len(y_model)
            )
        ).get_params()
        n_trees = max(1, round(settings["n_estimators"] * share_of_trees))
        #   (One source of random numbers for all of the batches: a seed
        #       would give each batch the same trees. Out-of-bag scores
        #       aren't used)
        settings.update(
            random_state=check_random_state(settings["random_state"]),
            oob_score=False,
            warm_start=False,
        )
        cpus = effective_n_jobs(settings["n_jobs"])
        batch = _trees_at_once(cpus, _most_tree_bytes(y_model, settings))

        #   Class probabilities, only for a group whose donors are never in
        #       a recipient's leaf
        probabilities_model = probabilities_impute = 0
        self.logging.info(f"     Fitting {n_trees} trees, up to {cpus} at a time")
        fitted = 0
        while fitted < n_trees:
            settings["n_estimators"] = min(batch, n_trees - fitted)
            fitted += settings["n_estimators"]
            forest = random_forest_classifier(settings).fit(
                X_model, y_model, sample_weight=weight
            )
            donor_leaves = forest.apply(X_model)
            recipient_leaves = forest.apply(X_impute)
            for t in range(donor_leaves.shape[1]):
                hot_deck.add_tree(donor_leaves[:, t], recipient_leaves[:, t])
            if donate_by:
                share = settings["n_estimators"] / n_trees
                probabilities_model += share * _probabilities(forest, X_model)
                probabilities_impute += share * _probabilities(forest, X_impute)
            batch = _trees_at_once(cpus, max(tree.tree_.value.nbytes for tree in forest.estimators_))
            #   Before the next batch is fit, not after
            del forest

        matched_donor_idx = hot_deck.donors
        if avoid is not None and (none := np.flatnonzero(matched_donor_idx == -1)).size:
            #   Every donor in their leaves had the one to avoid: any other donor (in their group)
            in_group = (np.zeros(len(y_model), int), np.zeros(len(none), int))
            if donate_by:
                in_group = (donor_groups, recipient_groups[none])
            matched_donor_idx[none] = draw_from_cells(
                in_group[0], in_group[1], weight_donors, rng, donor_values, avoid[none]
            )
            if (matched_donor_idx[none] == -1).any():
                #   (or every donor did)
                still = none[matched_donor_idx[none] == -1]
                self._warn(
                    f"     {len(still)} recipient(s) had no donor with a different answer than "
                    f"{self.variable.parameters[AVOID]}, and were given the same one"
                )
                matched_donor_idx[still] = draw_from_cells(
                    in_group[0], in_group[1][np.isin(none, still)], weight_donors, rng
                )
        self._match_nearest_where_no_leaf(
            matched_donor_idx,
            rng,
            probabilities_model,
            probabilities_impute,
            donor_groups,
            recipient_groups,
        )
        return matched_donor_idx

    def _hot_deck_in_steps(
        self,
        X_model: np.ndarray,
        y_model: np.ndarray,
        X_impute: np.ndarray,
        weight: np.ndarray | None,
        df_model_pl: pl.DataFrame,
        df_impute_pl: pl.DataFrame,
        donate_by: list[str],
        share_of_trees: float = 1,
    ) -> np.ndarray:
        """
        _random_tree_hot_deck() for steps= (see Parameters.Multinomial).

        The steps split the categories into cells. In each step, and for
        each cell that it splits, a forest fit to the cell's donors gives its
        recipients a donor, whose category says which cell they're in next.
        With split_within, one more forest in each cell with more than one
        category left. y_model is what that one predicts.
        """
        observed = df_model_pl[self.variable.impute_var]
        values = observed if observed.dtype.is_numeric() else observed.cast(pl.String)
        first = values.arg_unique()
        categories = observed.gather(first)
        #   Each donor's category, as its position in categories
        category = values.replace_strict(
            values.gather(first), pl.arange(0, len(first), eager=True), return_dtype=pl.Int64
        ).to_numpy()

        donors = np.full(X_impute.shape[0], -1, dtype=np.int64)
        cells = np.zeros(len(categories), dtype=np.int64)

        def _draw(y: np.ndarray, which: np.ndarray, label: str) -> None:
            """New donors for the recipients in these cells, from donors in the same one."""
            #   (before anyone has a donor, there's only one cell)
            now = np.where(donors >= 0, cells[category[donors]], cells[0])
            for cell in which:
                recipients = np.flatnonzero(now == cell)
                if len(recipients) == 0:
                    continue
                inside = np.flatnonzero(cells[category] == cell)
                self.logging.info(f"     {label}: {len(inside)} donors, {len(recipients)} recipients")
                donors[recipients] = inside[
                    self._random_tree_hot_deck(
                        X_model=X_model[inside],
                        y_model=y[inside],
                        X_impute=X_impute[recipients],
                        weight=None if weight is None else weight[inside],
                        df_model_pl=df_model_pl[inside],
                        df_impute_pl=df_impute_pl[recipients],
                        donate_by=donate_by,
                        share_of_trees=share_of_trees,
                        which=(label, cell),
                    )
                ]

        steps = step_codes(categories, self.variable.parameters["steps"])
        for i, codes in enumerate(steps, 1):
            after = split(cells, codes)
            splits = [cell for cell in np.unique(cells) if len(np.unique(after[cells == cell])) > 1]
            _draw(codes[category], splits, f"Step {i} of {len(steps)}")
            cells = after
        left = [cell for cell, n in zip(*np.unique(cells, return_counts=True)) if n > 1]
        if self.variable.parameters.get("split_within"):
            _draw(y_model, left, "Within a group")
        if (donors < 0).any():
            #   (every category that's observed is on the same side of every step)
            _draw(y_model, [cells[0]], "No step to choose with")
        return donors

    def _check_groups_have_donors(
        self, df_model_pl: pl.DataFrame, df_impute_pl: pl.DataFrame, donate_by: list[str]
    ):
        """
        No donors at all in a recipient's donate_by group is an error, as
        for pmm (see _find_nearest_neighbor): the restriction can't be met,
        and leaving the recipients unimputed would hide it.
        """
        missing_groups = (
            df_impute_pl.select(donate_by)
            .unique(maintain_order=True)
            .join(df_model_pl.select(donate_by).unique(), on=donate_by, how="anti", nulls_equal=True)
            .rows()
        )
        if missing_groups:
            message = (
                f"leaf matching for {self.variable.impute_var}: "
                f"{len(missing_groups)} donate_by={donate_by} group(s) "
                f"have recipients but no donors, so they can't be "
                f"matched within their group: {missing_groups[:20]}. "
                "Coarsen donate_by, or check why those groups have no "
                "observed values (Where/Where_predict)."
            )
            self.logging.error(message)
            raise ValueError(message)

    def _match_nearest_where_no_leaf(
        self,
        matched_donor_idx: np.ndarray,
        rng: np.random.Generator,
        match_values_model: np.ndarray,
        match_values_impute: np.ndarray,
        donor_groups: np.ndarray | None,
        recipient_groups: np.ndarray | None,
    ):
        """
        Fill in matched_donor_idx, in place, where it's -1 because no donor
        (in the recipient's donate_by group, if set) shares a leaf with it:
        one of the knearest donors in its group closest on match_values,
        the model's prediction (for a classifier, its class probabilities).
        """
        unmatched = np.flatnonzero(matched_donor_idx == -1)
        if len(unmatched) == 0:
            return
        knearest = self.variable.parameters.get("knearest") or 10
        self._warn(
            f"     {len(unmatched)} recipient(s) shared no leaf with any "
            f"donor (in their donate_by group, if set) - matched instead "
            f"to one of the {knearest} donors (in their group) nearest on "
            f"the model's prediction"
        )
        matched_donor_idx[unmatched] = match_nearest_brute(
            np.asarray(match_values_model),
            np.asarray(match_values_impute)[unmatched],
            knearest,
            rng,
            donor_groups,
            None if recipient_groups is None else recipient_groups[unmatched],
        )

    def _leaf_match_donor_positions(
        self,
        donor_leaves: np.ndarray,
        recipient_leaves: np.ndarray,
        df_model_pl: pl.DataFrame,
        df_impute_pl: pl.DataFrame,
        donate_by: list[str],
        match_values_model: np.ndarray,
        match_values_impute: np.ndarray,
    ) -> np.ndarray:
        """
        Leaf-co-occurrence donor-position matching, for
        ErrorDraw.leaf (RandomForest()/XGBoost()/CatBoost()/SklearnModel()
        mean-regression, and OrderedCategorical()): pool donors sharing a
        leaf with each recipient across every tree, optionally restricted
        within donate_by groups. donor_leaves/recipient_leaves must
        already be row-aligned with df_model_pl/df_impute_pl (same order,
        same row count).

        A recipient that shares no leaf with any donor (in its donate_by
        group, if set) - possible when a small group's donors never land in
        its leaves - falls back to pmm (_match_nearest_where_no_leaf).

        Returns an int64 array of matched donor row-positions into
        donor_leaves/df_model_pl, one per recipient row.
        """
        n_impute = recipient_leaves.shape[0]
        matched_donor_idx = np.full(n_impute, -1, dtype=np.int64)
        rng = RandomNumberGenerator()
        donor_groups = recipient_groups = None

        if donate_by:
            self.logging.info(f"     Matching donors within groups: {donate_by}")
            self._check_groups_have_donors(df_model_pl, df_impute_pl, donate_by)
            donor_groups, recipient_groups, _ = group_codes(
                df_model_pl.select(donate_by), df_impute_pl.select(donate_by)
            )
            model_pos_df = df_model_pl.select(donate_by).with_row_index(
                name="___row_pos___"
            )
            impute_pos_df = df_impute_pl.select(donate_by).with_row_index(
                name="___row_pos___"
            )
            model_groups = model_pos_df.partition_by(donate_by, as_dict=True)
            impute_groups = impute_pos_df.partition_by(donate_by, as_dict=True)
            for keyi, impute_part in impute_groups.items():
                impute_pos = impute_part["___row_pos___"].to_numpy()
                model_part = model_groups[keyi]
                model_pos = model_part["___row_pos___"].to_numpy()
                group_result = leaf_cooccurrence_match(
                    donor_leaves[model_pos], recipient_leaves[impute_pos], rng
                )
                valid = group_result != -1
                matched_donor_idx[impute_pos[valid]] = model_pos[group_result[valid]]
        else:
            matched_donor_idx = leaf_cooccurrence_match(
                donor_leaves, recipient_leaves, rng
            )

        self._match_nearest_where_no_leaf(
            matched_donor_idx,
            rng,
            match_values_model,
            match_values_impute,
            donor_groups,
            recipient_groups,
        )

        return matched_donor_idx

    def _leaf_gather_donations(
        self,
        df_model_pl: pl.DataFrame,
        matched_donor_idx: np.ndarray,
        donate_vars: list[str],
    ) -> pl.DataFrame:
        """
        Gather donate_vars from each recipient's matched donor row (see
        _leaf_match_donor_positions, or for multinomial()
        _random_tree_hot_deck) - shared by multinomial() and
        _regression_draw_errors's leaf branch. Unmatched recipients
        (matched_donor_idx == -1) come back null in every donate_vars
        column rather than an arbitrary donor's value.
        """
        n_unmatched = int((matched_donor_idx == -1).sum())

        #   Placeholder 0 for unmatched rows (gather needs a valid
        #       position) - nulled out below via the mask.
        gather_pos = np.where(matched_donor_idx == -1, 0, matched_donor_idx)
        df_donated = df_model_pl.select(donate_vars).__getitem__(gather_pos)
        if n_unmatched > 0:
            unmatched_mask = pl.Series("___unmatched___", matched_donor_idx == -1)
            df_donated = df_donated.with_columns(
                [
                    pl.when(unmatched_mask).then(None).otherwise(pl.col(c)).alias(c)
                    for c in donate_vars
                ]
            )

        return df_donated

    ##########################################################
    ##########################################################
    #   Imputation functions - END
    ##########################################################
    ##########################################################

    ##########################################################
    ##########################################################
    #   HELPERS - LightGBM - START
    ##########################################################
    ##########################################################

    def _lightgbm_cross_fit(
        self,
        lgbm_model: kit_lightgbm,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        cv_folds: int,
        predict,
        init_score: np.ndarray | None = None,
        same_folds: CrossFit | None = None,
    ) -> tuple[CrossFit, np.ndarray, np.ndarray, pl.DataFrame]:
        """
        cv_folds fold models trained like lgbm_model (see CrossFit): returns
        (cross_fit, donor predictions, recipient predictions, mean feature
        importance). predict(model, rows) -> a numpy array of predictions;
        init_score, if any, is the donors' fixed offset (group intercepts);
        same_folds, another model's CrossFit whose folds to use.
        """
        self.logging.info(f"     cv_folds={cv_folds}: predictions from {cv_folds} fold models")
        df_model_cv = NarwhalsType(df_model).to_polars().lazy().collect()
        df_impute_cv = NarwhalsType(df_impute).to_polars().lazy().collect()
        cross_fit = CrossFit(
            cv_folds, df_model_cv.height, df_impute_cv, self.index, same_folds=same_folds
        )

        def _fit_fold(train_mask):
            fold_lgbm = kit_lightgbm(
                df=df_model_cv.filter(train_mask),
                y=self.variable.impute_var,
                formula=self.variable.model,
                weight=self.weight,
                parameters=lgbm_model.model_parameters(),
                init_score=None if init_score is None else init_score[train_mask],
            )
            fold_lgbm.parameters["seed"] = generate_seed()
            fold_lgbm.train(show_eval=False)
            return fold_lgbm

        p_model, p_impute = cross_fit.fit(
            _fit_fold,
            lambda m, mask: predict(m, df_model_cv.filter(mask)),
            lambda m, mask: predict(m, df_impute_cv.filter(mask)),
        )
        return cross_fit, p_model, p_impute, mean_importance(cross_fit.models)

    def _match_on(self, df_model: IntoFrameT) -> list:
        """pmm's match_on: [None], y as is, if it's not set or the variable is a yes/no."""
        return self.variable.match_targets(df_model)

    def _group_intercept_cols(self, n: int = 1) -> list[str]:
        """Where the group effects are kept for the next iteration, for each match_on entry."""
        name = f"___group_intercept_{self.variable.impute_var}___"
        return [name] + [f"{name}{i}" for i in range(2, n + 1)]

    def _lightgbm_fit_target(
        self,
        model: kit_lightgbm,
        df_impute: IntoFrameT,
        predict: Callable,
        cross_fit: CrossFit | None,
    ) -> tuple[np.ndarray, np.ndarray, Callable]:
        """
        Fit another model, with cross_fit's folds: (donor predictions,
        recipient predictions, predict(rows) for recipients read again).
        """
        if cross_fit is not None:
            fit, p_model, p_impute, _ = self._lightgbm_cross_fit(
                lgbm_model=model,
                df_model=model.df,
                df_impute=df_impute,
                cv_folds=cross_fit.cv_folds,
                predict=predict,
                init_score=model.init_score,
                same_folds=cross_fit,
            )
            return p_model, p_impute, lambda rows: fit.predict_rows(rows, predict)
        model.parameters["seed"] = generate_seed()
        model.train(show_eval=False)
        return predict(model, model.df), predict(model, df_impute), lambda rows: predict(model, rows)

    def _log_feature_table(
        self,
        df_importance: IntoFrameT,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        cols_feature: list[str],
    ) -> None:
        """
        Log each feature's importance (with verbose, beside its share missing
        and mean, for donors and recipients).
        """
        if not self.verbose:
            print_longer_table(df=df_importance, logging=self.logging)
            return
        statistics = Statistics(stats=["share|missing", "mean"], columns=cols_feature)
        stats_model = StatCalculator(
            df=df_model, statistics=statistics, display=False, round_output=True
        )
        stats_impute = StatCalculator(
            df=df_impute, statistics=statistics, display=False, round_output=True
        )

        def _prefixed(df_estimates, prefix: str):
            return (
                nw.from_native(df_estimates)
                .rename({vari: f"{prefix}\n{vari}" for vari in safe_columns(df_estimates)})
                .rename({f"{prefix}\nVariable": "Feature"})
                .to_native()
            )

        print_longer_table(
            df=join_list(
                [
                    df_importance,
                    _prefixed(stats_model.df_estimates, "Model"),
                    _prefixed(stats_impute.df_estimates, "Impute"),
                ],
                how="left",
                on=["Feature"],
            ),
            logging=self.logging,
        )

    def _lightgbm_simple(
        self,
        models: list[kit_lightgbm],
        df: IntoFrameT,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        df_winsor: IntoFrameT,
    ):
        lgbm_model = models[0]
        donate_vars = [self.variable.impute_var]
        if "donate_list" in self.variable.parameters:
            if len(self.variable.parameters["donate_list"]) > 0:
                donate_vars.extend(self.variable.parameters["donate_list"])

        #   With group_levels, LightGBM's own part (on the logit scale for a
        #       binary objective); the group intercepts are added below
        group_levels = self.variable.parameters.get("group_levels") or []
        binary = is_binary_objective(lgbm_model.parameters)
        raw_score = bool(group_levels) and binary
        u_prior = lgbm_model.init_score
        match_on = self._match_on(df_model)

        def _predict_np(model: kit_lightgbm, rows) -> np.ndarray:
            pred = model.predict(df_predict=rows, name="___prediction", raw_score=raw_score)
            return nw.from_native(pred).lazy().collect()["___prediction"].to_numpy()

        #   cv_folds: donors and recipients predicted by fold models (see
        #       CrossFit and Parameters._tabular_ml_params's cv_folds), and
        #       no model fit on all donors; otherwise the one in-sample fit
        cv_folds = fold_count(
            self.variable.parameters.get("cv_folds", 0), df_model, self.variable.impute_var
        )
        cross_fit = None
        if cv_folds and cv_folds > 1:
            cross_fit, p_model, p_impute, df_importance = self._lightgbm_cross_fit(
                lgbm_model=lgbm_model,
                df_model=lgbm_model.df,
                df_impute=df_impute,
                cv_folds=cv_folds,
                predict=_predict_np,
                init_score=u_prior,
            )
        else:
            lgbm_model.parameters["seed"] = generate_seed()
            lgbm_model.train(show_eval=False)
            df_importance = lgbm_model.importance()

        cols_feature = (
            nw.from_native(df_importance).lazy().collect()["Feature"].to_list()
        )

        if safe_height(df_importance) == 0:
            self.logging.info(
                "**********************************************************"
            )
            self.logging.info(
                "**********************************************************"
            )
            self.logging.info(
                "**********************************************************"
            )
            self.logging.info(f"Lightgbm failed for {self.variable.impute_var}")
            self.logging.info("    Falling back to a random draw")
            self.logging.info(
                "**********************************************************"
            )
            self.logging.info(
                "**********************************************************"
            )
            self.logging.info(
                "**********************************************************"
            )

            stat_match_var = "___stat_match_var___"
            df_model = nw.from_native(df_model).with_columns(
                nw.lit(1).alias(stat_match_var)
            )
            df_impute = nw.from_native(df_impute).with_columns(
                nw.lit(1).alias(stat_match_var)
            )

            (df_impute, _) = self._statmatch_merge(
                df_donors=df_model,
                df_recipients=df_impute,
                donate_vars=donate_vars,
                model=[stat_match_var],
            )

            self._post_impute_statistics(
                df_model=df_model, df_impute=df_impute, donate_vars=donate_vars
            )
            df = self._merge_imputes_to_df(
                df_imputed=df_impute, df=df, merge_list=donate_vars
            )

            return df

        self._log_feature_table(df_importance, df_model, df_impute, cols_feature)
        del df_importance

        if cross_fit is not None:
            predict_model = NarwhalsType(df_model).from_polars(
                pl.DataFrame({"___prediction": p_model})
            )
            predict_impute = NarwhalsType(df_impute).from_polars(
                pl.DataFrame({"___prediction": p_impute})
            )
        else:
            predict_impute = lgbm_model.predict(
                df_predict=df_impute, name="___prediction", raw_score=raw_score
            )
            predict_model = lgbm_model.predict(name="___prediction", raw_score=raw_score)

        joint = JointDraws() if len(match_on) > 1 else None
        #   Each match_on entry's group effects
        group_fits = {}
        if group_levels:
            group_fit = self._lightgbm_group_effects(
                df_model=df_winsor,
                df_impute=df_impute,
                f_model=nw.from_native(predict_model)
                .lazy()
                .collect()["___prediction"]
                .to_numpy(),
                f_impute=nw.from_native(predict_impute)
                .lazy()
                .collect()["___prediction"]
                .to_numpy(),
                binary=binary,
                joint=joint,
            )
            group_fits["___prediction"] = group_fit
            predict_model = NarwhalsType(df_model).from_polars(
                pl.DataFrame({"___prediction": group_fit["pred_model"]})
            )
            predict_impute = NarwhalsType(df_impute).from_polars(
                pl.DataFrame({"___prediction": group_fit["pred_impute"]})
            )
            group_fit["add_groups"] = self._group_effects_by_row(df_impute, group_fit["u_impute"])

        #   Each other match_on entry: its predictions for donors and
        #       recipients, and predict(rows) for later within-unit rounds
        predict_others = {}
        for i, column in enumerate(prediction_columns(match_on)[1:], start=1):
            df_target = models[i].df
            self._lightgbm_start_from(models[i], self._lightgbm_prior_intercepts(df_model, i))
            p_model, p_impute, predict_others[column] = self._lightgbm_fit_target(
                model=models[i], df_impute=df_impute, predict=_predict_np, cross_fit=cross_fit
            )
            if group_levels:
                group_fit = self._lightgbm_group_effects(
                    df_target, df_impute, p_model, p_impute, binary=False, entry=i, joint=joint
                )
                group_fit["add_groups"] = self._group_effects_by_row(df_impute, group_fit["u_impute"])
                group_fits[column] = group_fit
                p_model, p_impute = group_fit["pred_model"], group_fit["pred_impute"]
            predict_model = concat_wrapper(
                [predict_model, NarwhalsType(df_model).from_polars(pl.DataFrame({column: p_model}))],
                how="horizontal",
            )
            predict_impute = concat_wrapper(
                [predict_impute, NarwhalsType(df_impute).from_polars(pl.DataFrame({column: p_impute}))],
                how="horizontal",
            )

        df_model = concat_wrapper([df_model, predict_model], how="horizontal")

        df_impute = concat_wrapper([df_impute, predict_impute], how="horizontal")

        predict_model = (
            nw.from_native(self.variable.df_impute_original_where(df=df_model))
            .select([self.variable.impute_var, "___prediction"])
            .lazy()
            .collect()
            .to_native()
        )

        predict_impute = (
            nw.from_native(self.variable.df_impute_original_where(df=df_impute))
            .select([self.variable.impute_var, "___prediction"])
            .lazy()
            .collect()
            .to_native()
        )

        if predict_model is not None:
            if safe_height(predict_model) == 0:
                predict_model = None

        if predict_model is None:
            predict_model = (
                nw.from_native(self.variable.df_where(df=df_model))
                .select([self.variable.impute_var, "___prediction"])
                .lazy()
                .collect()
                .to_native()
            )

        self.logging.info("Predictions")
        self.logging.info(
            pl.concat(
                [
                    (
                        NarwhalsType(predict_model)
                        .to_polars()
                        .lazy()
                        .collect()
                        .rename({"___prediction": "Model (yhat)"})
                        .describe()
                    ),
                    (
                        NarwhalsType(predict_impute)
                        .to_polars()
                        .lazy()
                        .collect()
                        .rename({"___prediction": "Imputed (yhat)"})
                        .describe()
                        .select("Imputed (yhat)")
                    ),
                ],
                how="horizontal",
            )
        )

        #   Draw as if binary or continuous (does nothing if draw is pmm)
        if (
            type(
                nw.from_native(df_model)
                .lazy()
                .collect_schema()[self.variable.impute_var]
            )
            is nw.Boolean
        ):
            regmodel = Parameters.RegressionModel.Logit
        else:
            regmodel = Parameters.RegressionModel.OLS

        def _draw(rows):
            return self._regression_draw_errors(
                df_model=df_model, df_impute=rows, regmodel=regmodel
            )

        def _predict(rows):
            #   Later within-unit rounds
            if cross_fit is not None:
                prediction = cross_fit.predict_rows(rows, _predict_np)
            else:
                prediction = _predict_np(lgbm_model, rows)
            if group_levels:
                prediction = prediction + group_fits["___prediction"]["add_groups"](rows)
                if binary:
                    prediction = 1.0 / (1.0 + np.exp(-prediction))
            predictions = {"___prediction": prediction}
            for column, predict_other in predict_others.items():
                predictions[column] = predict_other(rows)
                if group_levels:
                    predictions[column] = predictions[column] + group_fits[column]["add_groups"](rows)
            return concat_wrapper([rows, NarwhalsType(rows).from_polars(pl.DataFrame(predictions))], how="horizontal")

        df, df_impute = self._draw_rounds(
            df=df,
            df_impute=df_impute,
            draw=_draw,
            predict=_predict,
            merge_list=donate_vars,
        )
        self._post_impute_statistics(
            df_model=df_model, df_impute=df_impute, donate_vars=donate_vars
        )
        if group_levels:
            df_group_intercepts = NarwhalsType(df_model).from_polars(self._all_group_intercepts(group_fits.values()))
            df = self._persist_group_intercepts(df, df_group_intercepts, group_levels)

        return df

    def _lightgbm_prior_intercepts(self, df_model: IntoFrameT, entry: int = 0) -> np.ndarray | None:
        """
        With group_levels, each donor row's group intercept from the last
        SRMI iteration (0 in the first) - LightGBM's fixed offset
        (see _lightgbm_start_from), so it fits what the group effects don't
        explain. None without group_levels. entry: which match_on entry's.
        """
        if not self.variable.parameters.get("group_levels"):
            return None
        col = self._group_intercept_cols(entry + 1)[entry]
        df_pl = NarwhalsType(df_model).to_polars().lazy().collect()
        if col in df_pl.columns:
            return df_pl[col].fill_null(0.0).cast(pl.Float64).to_numpy()
        return np.zeros(df_pl.height)

    def _lightgbm_start_from(self, model: kit_lightgbm, group_effects: np.ndarray | None) -> None:
        """
        Fit the model to what the donors' group effects don't explain: its
        fixed offset (init_score), which isn't in its predictions. With an
        offset, LightGBM doesn't start from the average, and its trees would
        be used up on getting there if a yes is rare (far from 0 on the logit
        scale). So the average is in the offset too. The group effects' own
        constant adds it back.
        """
        if group_effects is None:
            return
        y = nw.from_native(model.df).lazy().select(nw.col(model.y).cast(nw.Float64)).collect()[model.y].to_numpy()
        average = y.mean()
        if is_binary_objective(model.parameters):
            average = np.clip(average, 1 / (2 * len(y)), 1 - 1 / (2 * len(y)))
            average = np.log(average / (1 - average))
        model.init_score = group_effects + (average - group_effects.mean())

    def _start_from_groups(self, models: list[kit_lightgbm], df_model: IntoFrameT, folds: int) -> None:
        """
        For the tuner: models as they are in a run after its first iteration,
        when there are group effects from the last one. They're from the same
        models with the settings that aren't tuned.
        """
        if not self.variable.parameters.get("group_levels"):
            return
        if self.variable.parameters.get("quantiles"):
            with_groups = self._lightgbm_quantile_groups(models[0], df_model, df_model, models[0].df)["lgbm_model"]
            for model in models:
                model.df, model.formula = with_groups.df, with_groups.formula
            return
        for i, model in enumerate(models):
            binary = is_binary_objective(model.parameters)

            def _predict(fitted: kit_lightgbm, rows) -> np.ndarray:
                pred = fitted.predict(df_predict=rows, name="___prediction", raw_score=binary)
                return nw.from_native(pred).lazy().collect()["___prediction"].to_numpy()

            self._lightgbm_start_from(model, np.zeros(safe_height(model.df)))
            _, f, _, _ = self._lightgbm_cross_fit(
                lgbm_model=model, df_model=model.df, df_impute=model.df, cv_folds=folds, predict=_predict,
                init_score=model.init_score,
            )  # fmt: skip
            effects = self._lightgbm_group_effects(model.df, model.df, f, f, binary=binary, entry=i)
            self._lightgbm_start_from(model, effects["u_model"])

    def _group_effects_by_row(self, df_impute: IntoFrameT, u_impute: np.ndarray) -> Callable:
        """
        The recipients' drawn group effects for any of their rows, read again:
        everyone keeps theirs when a unit's members are drawn in turn.
        """
        by_row = (
            NarwhalsType(df_impute).to_polars().lazy().select(self.index).collect().with_columns(___u___=pl.Series(u_impute))
        )

        def _of(rows: IntoFrameT) -> np.ndarray:
            ids = NarwhalsType(rows).to_polars().lazy().select(self.index).collect()
            return ids.join(by_row, on=self.index, how="left", maintain_order="left")["___u___"].to_numpy()

        return _of

    def _lightgbm_group_effects(
        self,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        f_model: np.ndarray,
        f_impute: np.ndarray,
        binary: bool,
        entry: int = 0,
        joint: JointDraws | None = None,
    ) -> dict:
        """
        Group intercepts for LightGBM with group_levels, given its
        predictions f (fit with the last iteration's intercepts as a fixed
        offset - the raw logit score for a binary objective), as in mixed-
        effects boosting (GPBoost-style backfitting, one step per SRMI
        iteration):
          - continuous: the random-intercept model (EM) on y - f, then a
            draw (as _fit_group_intercepts does for RandomForest() etc.)
          - binary: the logistic GLMM with f as an offset plus a free
            intercept, by Polya-Gamma Gibbs (logit_gibbs)
        Returns the matching predictions (donors: posterior mean
        intercepts; recipients: a draw), and df_group_intercepts to persist.
        entry, joint: which match_on entry, and the random numbers for all of
        their draws.
        """
        impute_var = self.variable.impute_var
        group_levels = self.variable.parameters["group_levels"]
        k = self.variable.parameters.get("group_shrinkage_k", None)
        prior_col = self._group_intercept_cols(entry + 1)[entry]

        df_model_pl = NarwhalsType(df_model).to_polars().lazy().collect()
        df_impute_pl = NarwhalsType(df_impute).to_polars().lazy().collect()
        groups = encode_groups(df_model_pl, df_impute_pl, group_levels)
        y = df_model_pl[impute_var].cast(pl.Float64).to_numpy()
        n_rows = len(y)
        #   Unweighted, with posterior draws - see _fit_group_intercepts
        w = np.ones(n_rows)
        rng = RandomNumberGenerator()
        self._warn_sparse_group_levels(groups)

        if binary:
            v_start = None
            if prior_col in df_model_pl.columns:
                v_start = groups.finest_from_rows(
                    df_model_pl[prior_col].fill_null(0.0).cast(pl.Float64).to_numpy()
                )
            draws = logit_gibbs(
                groups,
                np.ones((n_rows, 1)),
                y,
                w,
                rng=rng,
                draw_variances=True,
                variance_ratio_k=k,
                init_v_finest=v_start,
                offset=f_model,
                #   Warm-started from the last SRMI iteration's intercepts
                n_burn=gibbs_burn_in(warm=v_start is not None),
                n_keep=GIBBS_KEEP,
            )
            fit = draws.fit
            sigma2_draw = draws.sigma2_draw
            eta_model = f_model + float(draws.beta[0]) + fit.total_model(groups)
            u_impute = float(draws.beta_draw[0]) + groups.total_impute(draws.v_draw)
            pred_model = 1.0 / (1.0 + np.exp(-eta_model))
            pred_impute = 1.0 / (1.0 + np.exp(-(f_impute + u_impute)))
            n_steps, step_label = fit.n_iter, "Gibbs sweeps"
        else:
            #   LightGBM fit around the offset, with no fitted constant of
            #       its own - center its residual so the intercepts (mean 0)
            #       don't have to absorb a level shift
            shift = float(np.average(y - f_model, weights=w))
            resid = y - f_model - shift
            fit = fit_intercepts(groups, resid, w, rng, variance_ratio_k=k)
            rng_draw = rng if joint is None else joint.rng(resid)
            v_draw, sigma2_draw = draw_intercepts(groups, resid, w, fit, rng_draw, variance_ratio_k=k)
            pred_model = f_model + shift + fit.total_model(groups)
            u_impute = shift + groups.total_impute(v_draw)
            pred_impute = f_impute + u_impute
            n_steps, step_label = 1, "backfitting step"
            if not fit.converged:
                self._warn(
                    f"     group_levels: the variance components didn't converge in "
                    f"{fit.n_iter} iterations"
                )

        self._log_group_intercepts(
            groups, fit, sigma2_draw, binary, n_steps, step_label, k
        )
        return dict(
            pred_model=pred_model,
            pred_impute=pred_impute,
            u_model=fit.total_model(groups),
            u_impute=u_impute,
            df_group_intercepts=groups.by_group(fit, prior_col),
            sigma2=fit.sigma2.copy(),
        )

    def _fit_quantile_boosters(self, lgbm_model: kit_lightgbm, quantiles: list) -> dict:
        """
        One LightGBM booster per quantile: {q: {"booster", "seed"}}.

        LightGBM's quantile objective gains little from more threads, so the
        quantiles are fit at the same time instead, within this job's thread
        budget (num_threads, else config.cpus): as many fits at once as the
        budget allows, the budget split between them, never more threads in
        all. The first fit runs alone and builds the binned Dataset the rest
        share. Seeds are drawn in the same order as fitting one at a time
        (the first fit reseeds from its own seed when it prepares the
        parameters), so the boosters - and the imputes - are the same.
        """
        from concurrent.futures import ThreadPoolExecutor

        from .. import config

        budget = int(lgbm_model.parameters.get("num_threads") or config.cpus or 1)
        budget = max(1, budget)

        q_first = quantiles[0]
        self.logging.info(f"Running LightGBM for q={q_first}")
        lgbm_model.parameters["alpha"] = q_first
        lgbm_model.parameters["seed"] = generate_seed()
        lgbm_model.train(show_eval=False)
        fitted = {
            q_first: {"booster": lgbm_model.model, "seed": lgbm_model.parameters["seed"]}
        }

        rest = quantiles[1:]
        if not rest:
            return fitted
        seeds = {qi: generate_seed() for qi in rest}
        n_workers = min(budget, len(rest))
        threads_each = max(1, budget // n_workers)
        for qi in rest:
            self.logging.info(f"Running LightGBM for q={qi}")
        self.logging.info(
            f"     {n_workers} at a time, {threads_each} thread(s) each"
        )

        def _fit(qi):
            return lgbm_model.train_booster(
                alpha=qi, seed=seeds[qi], num_threads=threads_each
            )

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            boosters = list(pool.map(_fit, rest))
        for qi, booster in zip(rest, boosters):
            fitted[qi] = {"booster": booster, "seed": seeds[qi]}
        return fitted

    def _lightgbm_quantile_groups(
        self, lgbm_model: kit_lightgbm, df_model: IntoFrameT, df_impute: IntoFrameT, df_winsor: IntoFrameT
    ) -> dict:
        """
        group_levels with quantiles: a mean model with group intercepts, as
        _lightgbm_simple fits, and then the total intercept is a predictor in
        each quantile's model (donors: posterior mean; recipients: their
        draw). So a group can have a different effect on each quantile. Taking
        the intercepts out of y instead would move them all the same amount: a
        low-paid occupation's lowest earnings would be negative.

        Returns a dict: lgbm_model (for the quantiles, not fit yet), add_to
        (recipients' rows with the predictor), predict_mean (the mean model's
        predictions for recipients read again), p_model / p_impute (its
        predictions, to match on), df_group_intercepts to persist.
        """
        impute_var = self.variable.impute_var
        u_col = "___group_effect___"
        parameters = lgbm_model.model_parameters()

        def _predict_np(model: kit_lightgbm, rows) -> np.ndarray:
            pred = model.predict(df_predict=rows, name="___yhat")
            return nw.from_native(pred).lazy().collect()["___yhat"].to_numpy()

        def _column(like: IntoFrameT, name: str, values: np.ndarray) -> IntoFrameT:
            return NarwhalsType(like).from_polars(pl.DataFrame({name: values}))

        self.logging.info("     group_levels: running LightGBM for the mean, for the group effects")
        mean_model = kit_lightgbm(
            df=df_winsor,
            y=impute_var,
            formula=self.variable.model,
            weight=self.weight,
            parameters={**{k: v for k, v in parameters.items() if k != "alpha"}, "objective": "regression"},
        )
        self._lightgbm_start_from(mean_model, self._lightgbm_prior_intercepts(df_model))
        cv_folds = fold_count(self.variable.parameters.get("cv_folds", 0), df_model, impute_var)
        cross_fit = None
        if cv_folds and cv_folds > 1:
            cross_fit = CrossFit(cv_folds, safe_height(df_model), df_impute, self.index)
        f_model, f_impute, predict_mean = self._lightgbm_fit_target(
            model=mean_model, df_impute=df_impute, predict=_predict_np, cross_fit=cross_fit
        )
        fit = self._lightgbm_group_effects(df_winsor, df_impute, f_model, f_impute, binary=False)
        add_groups = self._group_effects_by_row(df_impute, fit["u_impute"])

        formula = self.variable.model
        quantile_model = kit_lightgbm(
            df=concat_wrapper([df_winsor, _column(df_winsor, u_col, fit["pred_model"] - f_model)], how="horizontal"),
            y=impute_var,
            formula=[*formula, u_col] if isinstance(formula, list) else f"{formula} + {u_col}",
            weight=self.weight,
            parameters=parameters,
        )
        return dict(
            lgbm_model=quantile_model,
            add_to=lambda rows: concat_wrapper([rows, _column(rows, u_col, add_groups(rows))], how="horizontal"),
            predict_mean=lambda rows: _column(rows, "___yhat", predict_mean(rows) + add_groups(rows)),
            p_model=_column(df_model, "___yhat", fit["pred_model"]),
            p_impute=_column(df_impute, "___yhat", fit["pred_impute"]),
            df_group_intercepts=NarwhalsType(df_model).from_polars(fit["df_group_intercepts"]),
        )

    def _lightgbm_quantiles(
        self,
        models: list[kit_lightgbm],
        df: IntoFrameT,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        df_winsor: IntoFrameT,
    ):
        #   One set of binned data for all of them (see _fit_quantile_boosters)
        lgbm_model, quantiles = models[0], [model.parameters["alpha"] for model in models]

        predict_impute = None
        predict_model = None

        df_impute = nw.from_native(df_impute).sort(self.index).to_native()

        group_levels = self.variable.parameters.get("group_levels") or []
        if group_levels:
            group_fit = self._lightgbm_quantile_groups(lgbm_model, df_model, df_impute, df_winsor)
            lgbm_model, df_impute = group_fit["lgbm_model"], group_fit["add_to"](df_impute)

        #   df_impute, the formula, and the other inputs to formula processing
        #       are the same for every quantile below (only alpha/the trained
        #       model change) - process it once here rather than re-parsing
        #       the formula/rebuilding the model matrix on every iteration.
        df_impute_processed = lgbm_model.process_predict_frame(df_impute)

        #   Run LightGBM for each quantile
        #   Each quantile's booster, for later within-unit rounds' predictions
        boosters = {}
        mean_booster = None
        cross_fit = None

        def _yhat(model: kit_lightgbm, rows) -> np.ndarray:
            pred = model.predict(df_predict=rows, name="___yhat")
            return nw.from_native(pred).lazy().collect()["___yhat"].to_numpy()

        fitted = self._fit_quantile_boosters(lgbm_model, quantiles)
        for qi in quantiles:
            self.logging.info(f"Predictions for q={qi}")
            lgbm_model.parameters["alpha"] = qi
            lgbm_model.parameters["seed"] = fitted[qi]["seed"]
            lgbm_model.model = fitted[qi]["booster"]
            boosters[qi] = lgbm_model.model

            #   Get the predictions
            p_impute = lgbm_model.predict(
                df_predict_processed=df_impute_processed, name=f"___p{qi}"
            )

            p_model = lgbm_model.predict(name=f"___p{qi}")

            #   if qi == 0.5:
            #   Basic correlation
            corr = (
                NarwhalsType(
                    concat_wrapper(
                        [
                            p_model,
                            nw.from_native(df_model)
                            .select(self.variable.impute_var)
                            .to_native(),
                        ],
                        how="horizontal",
                    )
                )
                .to_polars()
                .select(pl.corr(self.variable.impute_var, f"___p{qi}"))
                .item(0, 0)
            )

            self.logging.info(
                f"     Correlation between {self.variable.impute_var} and q={qi} prediction: {corr:,.3f}"
            )
            del corr
            #   Collect the predictions
            if predict_impute is None:
                predict_impute = p_impute
                predict_model = p_model
            else:
                predict_impute = concat_wrapper(
                    [predict_impute, p_impute], how="horizontal"
                )

                predict_model = concat_wrapper(
                    [predict_model, p_model], how="horizontal"
                )
            del p_impute, p_model

            self.logging.info("\n\n")

        statistics = Statistics(
            stats=["n", "n|missing", "mean", "std", "q25", "q50", "q75"],
            columns=safe_columns(predict_impute),
        )

        predict_both = concat_wrapper(
            [
                (
                    nw.from_native(predict_model).with_columns(
                        [nw.lit("Model").alias("Sample"), nw.lit(0).alias("___sort___")]
                    )
                ),
                (
                    nw.from_native(predict_impute).with_columns(
                        [
                            nw.lit("Imputed").alias("Sample"),
                            nw.lit(1).alias("___sort___"),
                        ]
                    )
                ),
            ],
            how="diagonal",
        )

        stats_both = StatCalculator(
            df=predict_both,
            by={"Sample": ["Sample", "___sort___"]},
            statistics=statistics,
            display=False,
            round_output=True,
        )

        stats_both.df_estimates = (
            nw.from_native(stats_both.df_estimates)
            .with_columns(nw.col("Variable").str.replace("___", ""))
            .sort(["Variable", "___sort___"])
            .with_columns(
                nw.when(nw.col("___sort___") == 0)
                .then(nw.col("Variable"))
                .otherwise(nw.lit(""))
                .alias("Variable")
            )
            .drop("___sort___")
            .to_native()
        )

        stats_both.print(sub_log=self.logging)

        del predict_both
        del stats_both

        errordraw = self.variable.parameters["error"]
        if group_levels:
            #   The mean model, with its group effects, is what they came from
            df_model = concat_wrapper([df_model, group_fit["p_model"]], how="horizontal")
            df_impute = concat_wrapper([df_impute, group_fit["p_impute"]], how="horizontal")
            knearest = self.variable.parameters.get("knearest", Parameters.pmm()["knearest"])
        elif errordraw == Parameters.ErrorDraw.pmm:
            #   Get the marginal by imputing with pmm
            #       If so, use pmm on the mean
            self.logging.info(
                "Running LightGBM for the mean for estimating the marginal distribution"
            )

            lgbm_model_pmm = lgbm_model

            if "alpha" in lgbm_model_pmm.parameters.keys():
                del lgbm_model_pmm.parameters["alpha"]
            lgbm_model_pmm.parameters["seed"] = generate_seed()
            lgbm_model_pmm.parameters["objective"] = "regression"

            donate_vars = [self.variable.impute_var]
            if "donate_list" in self.variable.parameters:
                if len(self.variable.parameters["donate_list"]) > 0:
                    donate_vars.extend(self.variable.parameters["donate_list"])

            #   cv_folds: donors and recipients predicted by fold models (see
            #       CrossFit and Parameters._tabular_ml_params's cv_folds),
            #       and no mean model fit on all donors
            cv_folds = fold_count(
                self.variable.parameters.get("cv_folds", 0), df_model, self.variable.impute_var
            )
            if cv_folds and cv_folds > 1:
                cross_fit, p_model_cv, p_impute_cv, df_importance = (
                    self._lightgbm_cross_fit(
                        lgbm_model=lgbm_model_pmm,
                        df_model=df_model,
                        df_impute=df_impute,
                        cv_folds=cv_folds,
                        predict=_yhat,
                    )
                )
                p_impute = NarwhalsType(df_impute).from_polars(
                    pl.DataFrame({"___yhat": p_impute_cv})
                )
            else:
                lgbm_model_pmm.train(show_eval=False)
                mean_booster = lgbm_model_pmm.model
                p_impute = lgbm_model_pmm.predict(df_predict=df_impute, name="___yhat")
                df_importance = lgbm_model_pmm.importance()

            df_impute = concat_wrapper([df_impute, p_impute], how="horizontal")
            cols_feature = (
                nw.from_native(df_importance).lazy().collect()["Feature"].to_list()
            )
            #   No features: the mean model made no splits (too few rows)
            if cols_feature:
                self._log_feature_table(df_importance, df_model, df_impute, cols_feature)
            else:
                self.logging.info("     The mean model made no splits")
            del df_importance

            if cross_fit is not None:
                p_model = pl.DataFrame({"___yhat": p_model_cv})
            else:
                p_model = lgbm_model_pmm.predict(name="___yhat")

            self.logging.info("Predictions")
            self.logging.info(
                pl.concat(
                    [
                        NarwhalsType(p_model)
                        .to_polars()
                        .lazy()
                        .collect()
                        .rename({"___yhat": "Model (yhat)"})
                        .describe(),
                        NarwhalsType(p_impute)
                        .to_polars()
                        .lazy()
                        .collect()
                        .rename({"___yhat": "Imputed (yhat)"})
                        .describe()
                        .select("Imputed (yhat)"),
                    ],
                    how="horizontal",
                )
            )
            df_model = concat_wrapper([df_model, p_model], how="horizontal")

            #   Basic correlation
            corr = (
                NarwhalsType(df_model)
                .to_polars()
                .lazy()
                .collect()
                .select(pl.corr(self.variable.impute_var, "___yhat"))
                .item(0, 0)
            )

            self.logging.info(
                f"     Correlation between {self.variable.impute_var} and prediction: {corr:,.3f}"
            )
            knearest = self.variable.parameters["knearest"]

        #   (Random draws have none of pmm's settings, but anyone they can't be made for is matched)
        donate_by = self.variable.parameters.get("donate_by") or []
        donate_vars = [self.variable.impute_var]
        if errordraw == Parameters.ErrorDraw.pmm:
            donate_vars.extend(self.variable.parameters.get("donate_list") or [])

        #   The quantile predictions ride along with each recipient row
        p_cols = safe_columns(predict_impute)
        df_impute = concat_wrapper([df_impute, predict_impute], how="horizontal")
        fallback = {}

        def _rank_align_donors(df_impute_part, df_marginal_part):
            #   _find_nearest_neighbor_by returns the recipients' index,
            #       donate_by and survey weight too - df_impute_part
            #       already has them, aligned with its rows (the donated
            #       values here are re-sorted, so these copies wouldn't be)
            marginal_drop = self.index + (list(donate_by) if donate_by else [])
            marginal_columns = nw.from_native(df_marginal_part).columns
            for weighti in (self.weight, self.original_variable.weight):
                if (
                    weighti != ""
                    and weighti in marginal_columns
                    and weighti not in marginal_drop
                ):
                    marginal_drop = marginal_drop + [weighti]
            return (
                nw.from_native(
                    concat_wrapper(
                        [
                            (
                                nw.from_native(df_impute_part)
                                .drop(donate_vars)
                                .sort("___y_draw")
                                .to_native()
                            ),
                            (
                                nw.from_native(df_marginal_part)
                                .drop(marginal_drop)
                                .sort(self.variable.impute_var)
                                .to_native()
                            ),
                        ],
                        how="horizontal",
                    )
                )
                .drop(["___yhat", "___y_draw"])
                .to_native()
            )


        def _draw(df_impute):
            nonlocal df_model
            predict_impute = nw.from_native(df_impute).select(p_cols).to_native()
            df_impute = nw.from_native(df_impute).drop(p_cols).to_native()
            if errordraw == Parameters.ErrorDraw.pmm:
                #   Get the quantile regression interpolated imputes
                #       Which are used for assigning ranks
                [_, predict_impute_values] = self._draw_interpolated_percentiles(
                    df=predict_impute, percentiles=quantiles
                )

                col_0 = (
                    nw.from_native(predict_impute_values).lazy().collect_schema().names()[0]
                )
                predict_impute_values = (
                    nw.from_native(predict_impute_values)
                    .rename({col_0: "___y_draw"})
                    .to_native()
                )

                #   Append the quantile imputes to the df_impute file
                df_impute = concat_wrapper(
                    [df_impute, predict_impute_values], how="horizontal"
                )

                df_impute_missing = (
                    nw.from_native(df_impute)
                    .filter(nw.col("___y_draw").is_null())
                    .to_native()
                )

                df_impute = (
                    nw.from_native(df_impute)
                    .filter(~nw.col("___y_draw").is_null())
                    .to_native()
                )

                #   Get the pmm imputes
                #       Which determine the marginal distribution and are the
                #       actual values imputed based on the quantile ranks assigned below
                df_marginal = self._find_nearest_neighbor_by(
                    df_model=df_model,
                    df_impute=df_impute,
                    knearest=knearest,
                    match_on=["___yhat"],
                    donate_vars=donate_vars,
                    donate_by=self.variable.parameters["donate_by"],
                )

                #   Rank-align recipients (sorted by their quantile-draw rank,
                #       ___y_draw) against the PMM-matched donors (sorted by the
                #       donated value) by pairing them positionally - this is
                #       what actually assigns which real donor value each
                #       recipient gets. donate_by groups must stay separate
                #       through this step: doing it globally would pair a
                #       recipient's rank against a donor value that was matched
                #       within a DIFFERENT donate_by group, silently mixing
                #       donor pools across strata even though
                #       _find_nearest_neighbor_by matched correctly within-group
                #       moments earlier.

                if donate_by:
                    df_impute_collected = (
                        nw.from_native(df_impute).lazy().collect().to_native()
                    )
                    df_marginal_collected = (
                        nw.from_native(df_marginal).lazy().collect().to_native()
                    )
                    d_impute_by = (
                        NarwhalsType(df_impute_collected)
                        .to_polars()
                        .partition_by(donate_by, as_dict=True, include_key=True)
                    )
                    d_marginal_by = (
                        NarwhalsType(df_marginal_collected)
                        .to_polars()
                        .partition_by(donate_by, as_dict=True, include_key=True)
                    )

                    df_impute = concat_wrapper(
                        [
                            _rank_align_donors(d_impute_by[keyi], d_marginal_by[keyi])
                            for keyi in d_impute_by.keys()
                        ],
                        how="diagonal",
                    )
                else:
                    df_impute = _rank_align_donors(df_impute, df_marginal)

                if safe_height(df_impute_missing) > 0:
                    df_impute = concat_wrapper(
                        [df_impute, df_impute_missing], how="diagonal"
                    )

            elif errordraw == Parameters.ErrorDraw.Random:
                #   Interpolate values from the quantile predictions
                [_, predict_impute_values] = self._draw_interpolated_percentiles(
                    df=predict_impute, percentiles=quantiles
                )

                col_rename = (
                    nw.from_native(predict_impute_values).lazy().collect_schema().names()[0]
                )
                predict_impute_values = predict_impute_values.rename(
                    {col_rename: self.variable.impute_var}
                )

                df_impute = concat_wrapper(
                    [
                        (nw.from_native(df_impute).drop(donate_vars).to_native()),
                        predict_impute_values,
                    ],
                    how="horizontal",
                )

            #   Anyone fall through?
            #   df_impute= df_impute.with_columns(pl.when(pl.col('_row_index_') <= 20).then(pl.lit(None)).otherwise(pl.col("var1")).alias("var1"))
            n_missing = safe_height(
                nw.from_native(df_impute)
                .filter(nw.col(self.variable.impute_var).is_null())
                .to_native()
            )

            if n_missing > 0:
                df_impute_mean = (
                    nw.from_native(df_impute)
                    .filter(nw.col(self.variable.impute_var).is_null())
                    .to_native()
                )

                #       If so, use pmm on the mean
                self.logging.info(
                    f"Running LightGBM for the mean for missing imputes for {n_missing} observations"
                )

                #   Get the predictions
                b_have_for_recipients = "___yhat" in safe_columns(df_impute_mean)
                if b_have_for_recipients:
                    b_have_for_recipients = (
                        safe_height(
                            nw.from_native(df_impute_mean)
                            .filter(nw.col("___yhat").is_null())
                            .to_native()
                        )
                        == 0
                    )

                b_have_for_donors = (
                    "___yhat" in nw.from_native(df_model).lazy().collect_schema().names()
                )
                if b_have_for_donors:
                    b_have_for_donors = (
                        safe_height(
                            nw.from_native(df_model)
                            .filter(nw.col("___yhat").is_null())
                            .to_native()
                        )
                        == 0
                    )

                #   A mean model only for whichever side lacks predictions
                if not (b_have_for_recipients and b_have_for_donors):
                    if "booster" not in fallback:
                        if mean_booster is not None:
                            fallback["booster"] = mean_booster
                        else:
                            #   Run the model
                            lgbm_model.parameters.pop("alpha", None)
                            lgbm_model.parameters["objective"] = "regression"
                            lgbm_model.train(show_eval=False)
                            fallback["booster"] = lgbm_model.model
                    lgbm_model.model = fallback["booster"]

                if not b_have_for_recipients:
                    p_impute = lgbm_model.predict(df_predict=df_impute_mean, name="___yhat")

                    df_impute_mean = concat_wrapper(
                        [df_impute_mean, p_impute], how="horizontal"
                    )
                if not b_have_for_donors:
                    p_model = lgbm_model.predict(name="___yhat")
                    df_model = concat_wrapper([df_model, p_model], how="horizontal")

                df_impute_mean = self._find_nearest_neighbor_by(
                    df_model=df_model,
                    df_impute=df_impute_mean,
                    knearest=self.variable.parameters.get("knearest", Parameters.pmm()["knearest"]),
                    match_on=["___yhat"],
                    donate_vars=donate_vars,
                    donate_by=donate_by,
                )

                df_impute = concat_wrapper(
                    [
                        (
                            nw.from_native(df_impute)
                            .filter(~nw.col(self.variable.impute_var).is_null())
                            .to_native()
                        ),
                        (nw.from_native(df_impute_mean).drop("___yhat").to_native()),
                    ],
                    how="diagonal",
                )

            return df_impute

        def _predict(rows):
            #   Later within-unit rounds: each quantile's booster (and the
            #       mean's, for pmm) on the refreshed rows
            rows = nw.from_native(rows).sort(self.index).to_native()
            if group_levels:
                rows = group_fit["add_to"](rows)
            processed = lgbm_model.process_predict_frame(rows)
            predictions = []
            for qi in quantiles:
                lgbm_model.model = boosters[qi]
                predictions.append(
                    lgbm_model.predict(df_predict_processed=processed, name=f"___p{qi}")
                )
            if group_levels:
                predictions.append(group_fit["predict_mean"](rows))
            elif mean_booster is not None:
                lgbm_model.model = mean_booster
                predictions.append(
                    lgbm_model.predict(df_predict_processed=processed, name="___yhat")
                )
            elif cross_fit is not None:
                predictions.append(
                    NarwhalsType(rows).from_polars(
                        pl.DataFrame({"___yhat": cross_fit.predict_rows(rows, _yhat)})
                    )
                )
            return concat_wrapper([rows] + predictions, how="horizontal")

        df, df_impute = self._draw_rounds(
            df=df,
            df_impute=df_impute,
            draw=_draw,
            predict=_predict,
            merge_list=donate_vars,
        )
        self._post_impute_statistics(
            df_model=df_model, df_impute=df_impute, donate_vars=donate_vars
        )
        if group_levels:
            df = self._persist_group_intercepts(df, group_fit["df_group_intercepts"], group_levels)
        return df

    ##########################################################
    ##########################################################
    #   HELPERS - LightGBM - START
    ##########################################################
    ##########################################################

    ##########################################################
    ##########################################################
    #   HELPERS - Regression - START
    ##########################################################
    ##########################################################
    def _check_probabilities(self, df_impute: IntoFrameT) -> None:
        """
        Your own model may return something else for a y/n, such as a score. (A
        few below 0 or above 1 are fine: a linear model's are always no or yes.)
        """
        predictions = nw.from_native(df_impute).lazy().select("___prediction").collect()["___prediction"]
        outside = ((predictions < 0) | (predictions > 1)).mean()
        if outside > 0.1:
            self._warn(
                f"{self.variable.impute_var}: {outside:.0%} of {self.variable.modeltype.name}'s predictions aren't "
                "between 0 and 1. error=Random uses them as the probability of a yes, so those are always yes or no"
            )

    def _regression_draw_errors(
        self,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        regmodel: Parameters.RegressionModel,
        errordraw: Parameters.ErrorDraw | None = None,
    ):
        if errordraw is None:
            if "error" in self.variable.parameters:
                errordraw = self.variable.parameters["error"]

        if errordraw == Parameters.ErrorDraw.Random:
            self.logging.info(
                "     error=Random: drawing a residual for each imputed value "
                "(not donating an observed value)"
            )
            rng = RandomNumberGenerator()

            #   Probit isn't an implemented RegressionModel option (see
            #   parameters.py) - only Logit needs the Bernoulli-style draw below.
            #   A y/n is a yes with the predicted probability, whichever model it's from
            schema = nw.from_native(df_model).lazy().collect_schema()
            if regmodel == Parameters.RegressionModel.Logit or schema[self.variable.impute_var] == nw.Boolean:
                #   Draw the values for df_impute from the uniform where 1 if <= prediction
                if isinstance(self.variable.modeltype, own_model.Imputer):
                    self._check_probabilities(df_impute)

                nw_type = NarwhalsType(df_impute)
                df_impute = (
                    nw.from_native(
                        concat_wrapper(
                            [
                                df_impute,
                                nw_type.from_polars(
                                    pl.from_numpy(
                                        rng.uniform(size=safe_height(df_impute)),
                                        schema={"___phat": pl.Float64},
                                    )
                                ),
                            ],
                            how="horizontal",
                        )
                    )
                    .with_columns(
                        (nw.col("___phat") <= nw.col("___prediction"))
                        .cast(nw.Boolean)
                        .alias(self.variable.impute_var)
                    )
                    .to_native()
                )
            elif regmodel in (Parameters.RegressionModel.OLS, None):
                #   None means a tree/ensemble estimator (RandomForest()/
                #       XGBoost()/CatBoost()/SklearnModel()) - regmodel is
                #       only ever set at all for the plain OLS/Logit
                #       RegressionModel enum (see _run_regression's own
                #       regmodel=None fallback comment). None of what
                #       follows reads anything OLS-specific though - just
                #       ___prediction and impute_var, both already generic
                #       to any model that reaches here - so it works
                #       identically well for a tree/ensemble estimator's
                #       continuous ___prediction.
                #   Get the sd of the errors in the model data set
                df_std = calculate_by(
                    df=(
                        nw.from_native(df_model)
                        .with_columns(
                            (
                                nw.col(self.variable.impute_var)
                                - nw.col("___prediction")
                            ).alias("___ehat")
                        )
                        .to_native()
                    ),
                    column_stats={"___ehat": ["std"]},
                    weight=self.weight,
                )

                std = nw.from_native(df_std).item(0, 0)

                #   Draw the values for df_impute
                nw_type = NarwhalsType(df_impute)
                df_impute = concat_wrapper(
                    [
                        df_impute,
                        nw_type.from_polars(
                            pl.from_numpy(
                                rng.normal(scale=std, size=safe_height(df_impute)),
                                schema={"___ehat": pl.Float64},
                            )
                        ),
                    ],
                    how="horizontal",
                )

                df_impute = (
                    nw.from_native(df_impute)
                    .with_columns(
                        (nw.col("___prediction") + nw.col("___ehat")).alias(
                            self.variable.impute_var
                        )
                    )
                    .to_native()
                )

        elif errordraw == Parameters.ErrorDraw.pmm:
            knearest = self.variable.parameters["knearest"]

            donate_vars = [self.variable.impute_var]
            if "donate_list" in self.variable.parameters:
                if len(self.variable.parameters["donate_list"]) > 0:
                    donate_vars.extend(self.variable.parameters["donate_list"])

            self.logging.info(
                f"     error=pmm: donating observed value(s) {donate_vars} from "
                f"{knearest}-nearest matched donors"
                + (
                    f", within donate_by={self.variable.parameters['donate_by']} groups"
                    if self.variable.parameters.get("donate_by")
                    else ""
                )
            )

            df_impute = self._find_nearest_neighbor_by(
                df_model=df_model,
                df_impute=df_impute,
                knearest=knearest,
                match_on=prediction_columns(self._match_on(df_model)),
                donate_vars=donate_vars,
                donate_by=self.variable.parameters["donate_by"],
            )

        elif errordraw == Parameters.ErrorDraw.leaf:
            #   Donor matching by tree leaf co-occurrence instead of
            #       PMM's knearest-on-scalar-yhat - RandomForest()/
            #       XGBoost()/CatBoost()/SklearnModel() only (see
            #       ErrorDraw.leaf's docstring). ___leaf_ids___ was
            #       persisted by _run_regression right after fitting -
            #       see its comment there for why it has to happen
            #       there, not here.
            donate_vars = [self.variable.impute_var]
            if "donate_list" in self.variable.parameters:
                if len(self.variable.parameters["donate_list"]) > 0:
                    donate_vars.extend(self.variable.parameters["donate_list"])

            leaf_col = "___leaf_ids___"
            nw_model_type = NarwhalsType(df_model)
            nw_impute_type = NarwhalsType(df_impute)
            df_model_pl = nw_model_type.to_polars().lazy().collect()
            df_impute_pl = nw_impute_type.to_polars().lazy().collect()

            if (
                leaf_col not in df_model_pl.columns
                or leaf_col not in df_impute_pl.columns
            ):
                message = (
                    f"error=ErrorDraw.leaf needs _run_regression to have "
                    f"persisted '{leaf_col}', but it's missing here - the "
                    f"fitted estimator likely doesn't expose leaf indices "
                    f"(see utilities/leaf_donor_matching.extract_leaf_indices)."
                )
                self.logging.error(message)
                raise RuntimeError(message)

            donor_leaves = df_model_pl[leaf_col].to_numpy()
            recipient_leaves = df_impute_pl[leaf_col].to_numpy()

            matched_donor_idx = self._leaf_match_donor_positions(
                donor_leaves=donor_leaves,
                recipient_leaves=recipient_leaves,
                df_model_pl=df_model_pl,
                df_impute_pl=df_impute_pl,
                donate_by=self.variable.parameters["donate_by"],
                match_values_model=df_model_pl["___prediction"].to_numpy(),
                match_values_impute=df_impute_pl["___prediction"].to_numpy(),
            )

            df_donated = self._leaf_gather_donations(
                df_model_pl=df_model_pl,
                matched_donor_idx=matched_donor_idx,
                donate_vars=donate_vars,
            )

            df_impute_pl = df_impute_pl.with_columns(
                [df_donated[c].alias(c) for c in donate_vars]
            )
            df_impute = nw_impute_type.from_polars(df_impute_pl)

        return df_impute

    def _text_predictors(self, df_model: pl.DataFrame) -> list[str]:
        """
        The text predictors (and the SRMI's categories that are numbers) in a model=
        list that have to be turned into 0/1 columns: none if the model handles text itself (LightGBM, XGBoost,
        CatBoost, your own model), or for any in categorical_feature.
        """
        if not self.variable.needs_indicators():
            return []
        declared = self.variable.parameters.get("categorical_feature") or []
        categories = self.variable.categories_as_indicators()
        return [
            c
            for c in self.variable.model
            if (df_model.schema[c] in (pl.String, pl.Categorical, pl.Enum) or c in categories)
            and c not in declared
        ]

    def _build_model_matrix(
        self,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        formula: str,
        min_n_x_var: int = 0,
    ) -> tuple[IntoFrameT, IntoFrameT, list[str]]:
        """
        Build the numeric predictor model matrix (df_model_mm/df_impute_mm)
        from either form of model= - a plain column list (raw columns,
        untouched, except that text becomes C(...) terms for models that
        only take numbers) or an R-style formula string (via ModelSpec, which
        one-hot-encodes any factor/categorical predictor term into
        numeric dummy columns regardless of which model ultimately
        consumes the result). Also applies min_n_x_var (drop sparse
        predictors) and, when set, categorical_feature (add those columns
        in raw, for whichever model choice's own estimator_prepare_data
        hook - see Parameters._categorical_enum_prepare_data - to cast to
        a native categorical dtype afterward).

        Shared by _run_regression() (OLS/Logit/RandomForest/XGBoost/
        CatBoost/SklearnModel) and multinomial()
        (RandomForestClassifier) - nothing about which model consumes
        df_model_mm/df_impute_mm affects how this is built; every one of
        them just needs a numeric matrix, whether from formula/C(...)
        encoding or the list form's untouched raw columns.

        df_model/df_impute must already be eager polars DataFrames (both
        callers collect via NarwhalsType before this).
        """
        from_list = type(self.variable.model) is list
        if from_list and (text := self._text_predictors(df_model)):
            #   The same as a formula with C() around the text columns
            declared = self.variable.parameters.get("categorical_feature") or []
            terms = [
                f"C({c})" if c in text else c
                for c in self.variable.model
                if c not in declared
            ]
            formula = f"~1+{'+'.join(terms)}"
            from_list = False

        if from_list:
            fb = FormulaBuilder(df=df_model, formula=formula)
            vars_rhs = fb.columns_rhs
            df_model_mm = df_model.select(vars_rhs)
            df_impute_mm = df_impute.select(vars_rhs)
        else:
            f = FormulaBuilder(formula=formula)
            f.remove_constant()
            #   Named to match the list-formula branch's vars_rhs above -
            #   the min_n_x_var block below references vars_rhs regardless
            #   of which branch built the model frame.
            vars_rhs = FormulaBuilder.columns_from_formula(formula=f.rhs())

            #   Fit the spec against the union of every frame it'll be
            #   reapplied to (with null_dummy=True) so a companion
            #   null-indicator column gets allocated for any predictor
            #   that's null in df_impute even if it has no nulls in
            #   df_model - otherwise a null showing up only at reapply time
            #   raises (no companion column was allocated for it when the
            #   spec's structure was fixed at fit time).
            frames_to_fit = [df_model.select(vars_rhs), df_impute.select(vars_rhs)]
            df_fit_union = pl.concat(frames_to_fit, how="diagonal")

            #   ModelSpec.from_formula() parses with survey_kit_formula's own
            #   parse_formula(), which (unlike FormulaBuilder's parsing)
            #   requires a "~" - f.rhs() is a bare rhs-only fragment.
            model_spec = ModelSpec.from_formula(
                f"~{f.rhs()}", df_fit_union, null_dummy=True
            )
            df_model_mm = model_spec.get_model_frame(df_model)
            df_impute_mm = model_spec.get_model_frame(df_impute)

        if min_n_x_var:
            self.logging.info(
                f"        Restricting to X variables with more than {min_n_x_var} observations != 0"
            )
            sc = StatCalculator(
                df=df_model_mm,
                statistics=Statistics(stats=["n|not0"], columns=vars_rhs),
                display=False,
                round_output=False,
            )
            #   round_output=False can leave df_estimates as a LazyFrame (see
            #   _post_impute_statistics's use of nw.from_native(...) on the
            #   same round_output=False output) - collect before the polars-
            #   native filter+bracket-index below, which only works on an
            #   eager DataFrame.
            df_n_not0 = nw.from_native(sc.df_estimates).lazy().collect().to_native()

            vars_rhs = df_n_not0.filter(pl.col("n (not 0)") >= min_n_x_var)[
                "Variable"
            ].to_list()
            self.logging.info(
                f"            Dropping {df_n_not0.filter(pl.col('n (not 0)') < min_n_x_var)['Variable'].to_list()}"
            )

            df_model_mm = df_model_mm.select(vars_rhs)
            df_impute_mm = df_impute_mm.select(vars_rhs)

        #   categorical_feature columns not referenced in the formula at
        #       all never reach df_model_mm/df_impute_mm through
        #       model_spec (only in the formula branch - the list branch
        #       above already selected them in as ordinary raw
        #       predictors), so add them in here as plain untouched
        #       columns, ready for estimator_prepare_data (below) to cast
        #       to a native categorical dtype. One that IS referenced
        #       (Variable._validate_estimator_available only allows this
        #       for a numeric-dtype column) already made it through as a
        #       plain passthrough term under its own name - skip it here,
        #       concatenating it again would raise on the duplicate name.
        categorical_feature = self.variable.parameters.get("categorical_feature")
        if categorical_feature and not from_list:
            missing_categorical = [
                c for c in categorical_feature if c not in df_model_mm.columns
            ]
            if missing_categorical:
                df_model_mm = pl.concat(
                    [df_model_mm, df_model.select(missing_categorical)],
                    how="horizontal",
                )
                df_impute_mm = pl.concat(
                    [df_impute_mm, df_impute.select(missing_categorical)],
                    how="horizontal",
                )

        return df_model_mm, df_impute_mm, vars_rhs

    def _prepare_tuning_data(
        self, df: IntoFrameT | None = None
    ) -> tuple[pl.DataFrame, np.ndarray, np.ndarray | None]:
        """
        Build (X, y, sample_weight) ready for Tuner.run_estimator() - the
        same formula/model-matrix/categorical-dtype preparation
        _run_regression uses at actual fit time (process_model -> df_model
        -> _build_model_matrix -> estimator_prepare_data), so a tuning pass
        searches against data shaped exactly like what the real fit will
        see. Used only by SRMI's _preprocess_tune, once, before any
        implicate/iteration runs - not part of the regular per-iteration
        imputation path (that's _run_regression itself).

        X is returned as a polars DataFrame, NOT a numpy array - XGBoost's/
        CatBoost's native categorical handling (Parameters.XGBoost()/
        CatBoost()'s categorical_feature -> estimator_prepare_data's fixed-
        category dtype cast, applied just above) needs that dtype to
        survive all the way into .fit() - a bare .to_numpy() would coerce
        it away and crash (XGBoost raises "could not convert string to
        float" if X is flattened to numpy first).
        """
        if df is None:
            df = self.df

        [fb, _, model_vars] = self.variable.process_model(df)
        keep_vars = list(model_vars) + self.index

        if self.weight != "" and self.weight not in keep_vars:
            keep_vars.append(self.weight)

        categorical_feature = self.variable.parameters.get("categorical_feature")
        if categorical_feature:
            for vari in categorical_feature:
                if vari not in keep_vars:
                    keep_vars.append(vari)

        df_model = self.df_model(df=df, keep_vars=keep_vars)
        df_model_pl = NarwhalsType(df_model).to_polars().lazy().collect()

        #   _build_model_matrix only needs a SECOND frame shaped the same
        #       way (its own docstring: "nothing about which model
        #       consumes df_model_mm/df_impute_mm affects how this is
        #       built") - reuse df_model_pl itself, there's no separate
        #       recipient frame at tuning time.
        df_model_mm, _, _ = self._build_model_matrix(
            df_model=df_model_pl, df_impute=df_model_pl, formula=fb.formula
        )

        prepare_data = self.variable.parameters.get("estimator_prepare_data")
        if prepare_data is not None:
            df_model_mm, _ = prepare_data(df_model_mm, df_model_mm)

        y = df_model_pl[self.variable.impute_var].to_numpy()
        sample_weight = (
            df_model_pl[self.weight].to_numpy() if self.weight != "" else None
        )
        return df_model_mm, y, sample_weight

    def _tuned_model_factory(self, model_factory):
        """
        Wrap model_factory (a zero-arg callable returning a fresh, unfitted
        sklearn-compatible estimator - see Parameters.RandomForest()/
        XGBoost()/CatBoost()/SklearnModel()) so every instance it produces
        gets this variable's own tuned hyperparameters applied, via
        .set_params(), on top of whatever model_factory already bakes in.
        No-op (returns model_factory unchanged) if this variable was never
        tuned (tune_hyperparameter_path unset, or nothing has been tuned
        there yet).

        Re-reads the tuned-parameters file from disk on every call (not
        just once/cached) - same reasoning as Survey_kit_Lightgbm's own
        load_tuned_parameters(): self.variable is a deepcopy (see
        Impute.__init__), so nothing set on a Tuner object elsewhere would
        survive here anyway, and re-reading works identically whether this
        runs in-process or in a parallel worker.
        """
        path_save = self.variable.path_tuned()
        if path_save == "":
            return model_factory

        def _wrapped():
            model = model_factory()
            tuned_params = load_tuned_params(path_save)
            if tuned_params:
                model.set_params(**tuned_params)
                #   A tuned bootstrap=False leaves no out-of-bag rows -
                #       drop RandomForest()'s default oob_score rather
                #       than fail at fit (donors then match in-sample)
                params = model.get_params()
                if params.get("oob_score") and params.get("bootstrap") is False:
                    model.set_params(oob_score=False)
            return model

        return _wrapped

    def _run_regression(
        self,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        model_vars: list,
        formula: str,
        regmodel: Parameters.RegressionModel | None = None,
        min_n_x_var: int = 0,
    ) -> tuple[IntoFrameT, IntoFrameT, IntoFrameT, IntoFrameT | None]:
        nw_model = NarwhalsType(df_model)
        nw_impute = NarwhalsType(df_impute)

        df_model = nw_model.to_polars().lazy().collect()
        df_impute = nw_impute.to_polars().lazy().collect()

        if regmodel is None:
            #   .get(), not ["model"] - RandomForest()/XGBoost()/CatBoost()/
            #       SklearnModel() don't set "model" at all (they set
            #       "estimator" instead, checked below), so this can
            #       legitimately stay None here without being a missing-key
            #       error.
            regmodel = self.variable.parameters.get("model")

        if "random_share" in self.variable.parameters.keys():
            random_share = self.variable.parameters["random_share"]
        else:
            random_share = 1
        if random_share < 1:
            self.logging.info(f"     Using a {random_share} subsample")
            df_model = df_model.sample(fraction=random_share, seed=generate_seed())

        df_model_mm, df_impute_mm, vars_rhs = self._build_model_matrix(
            df_model=df_model,
            df_impute=df_impute,
            formula=formula,
            min_n_x_var=min_n_x_var,
        )

        #   Set by Parameters.RandomForest()/XGBoost()/CatBoost()/
        #       SklearnModel() - a hook the model choice itself owns for
        #       whatever data prep IT needs (e.g. XGBoost/CatBoost casting
        #       their declared categorical columns to a fixed-category
        #       dtype) - _run_regression stays agnostic to what, if
        #       anything, actually happens here. Identity/no-op for
        #       OLS/Logit (no adapter at all) and for models that don't
        #       need any special prep.
        prepare_data = self.variable.parameters.get("estimator_prepare_data")
        if prepare_data is not None:
            df_model_mm, df_impute_mm = prepare_data(df_model_mm, df_impute_mm)

        #   Set by Parameters.RandomForest()/XGBoost()/CatBoost()/
        #       SklearnModel() - always a zero-arg factory already, not a
        #       preset name to resolve. Kept as a factory (not just one
        #       instance) so the CV-fold code below can build fresh
        #       instances that keep whatever hyperparameters the factory
        #       bakes in, rather than reconstructing with type(model)()
        #       and silently losing them.
        model_factory = self.variable.parameters.get("estimator")
        if model_factory is None:
            if regmodel == Parameters.RegressionModel.OLS:
                from sklearn.linear_model import LinearRegression

                model_factory = LinearRegression
            elif regmodel == Parameters.RegressionModel.Logit:
                model_factory = _logit
            # elif regmodel == Parameters.RegressionModel.Probit:

        #   Set by Parameters.RandomForest()/XGBoost()/CatBoost()/
        #       SklearnModel() when tune=True - wraps model_factory so
        #       every instance it produces (both here and the cv_folds
        #       loop below, which closes over this same model_factory)
        #       gets this variable's own tuned hyperparameters applied.
        #       No-op if this variable was never tuned.
        model_factory = self._tuned_model_factory(model_factory)

        #   Set by Parameters.Regression()/RandomForest()/XGBoost()/
        #       CatBoost()/SklearnModel() - nested random intercepts
        #       (e.g. state -> county -> household), fit jointly with the
        #       model by backfitting - see _fit_group_intercepts. The model
        #       is then the fixed part only: _predict below returns it, and
        #       the group intercepts are added back afterwards.
        errordraw = self.variable.parameters.get("error")
        group_levels = self.variable.parameters.get("group_levels", [])
        match_on = self._match_on(df_model)
        prior_intercept_cols = self._group_intercept_cols(len(match_on))
        joint = JointDraws() if len(match_on) > 1 else None

        def _fit(entry: int, same_folds: CrossFit | None = None) -> dict:
            """The model for one match_on entry (y as is, unless match_on is set)."""
            df_target = with_target(df_model, self.variable.impute_var, match_on, entry)
            if group_levels:
                return self._fit_group_intercepts(
                    df_model=df_target,
                    df_impute=df_impute,
                    df_model_mm=df_model_mm,  # noqa: F821 (deleted after use)
                    model_factory=model_factory,
                    regmodel=regmodel,
                    group_levels=group_levels,
                    prior_intercept_col=prior_intercept_cols[entry],
                    predict=lambda fit: _fixed_part(fit, same_folds),
                    joint=joint,
                )
            #   A 1-D target: a one-column frame is a column vector to sklearn,
            #       which warns (DataConversionWarning) for most estimators
            y_for_fit = df_target[self.variable.impute_var]
            fit_sample_weight = (
                df_model[self.weight].to_numpy() if self.weight != "" else None
            )
            model = model_factory()
            model.fit(
                X=df_model_mm,  # noqa: F821
                y=y_for_fit,
                **(
                    {}
                    if fit_sample_weight is None
                    else {"sample_weight": fit_sample_weight}
                ),
            )
            return dict(
                model=model,
                fit_factory=model_factory,
                y_for_fit=y_for_fit,
                fit_sample_weight=fit_sample_weight,
            )

        #   For Logit, model.predict() returns the hard 0/1 class label, not a
        #   probability - PMM matching and the "Random" error draw both need the
        #   continuous predicted probability (P(y=1|X)), so use predict_proba()
        #   instead. OLS has no predict_proba() and model.predict() is already
        #   the continuous yhat we want.
        #   With group_levels, model is the FIXED part only (for Logit, a
        #   linear fit on the logit scale - see _fit_group_intercepts), so
        #   _predict_raw gives that, and the group intercepts (and, for
        #   Logit, the inverse link) are applied once the predictions exist.
        def _predict_raw(fitted, X):
            if group_levels:
                return np.asarray(fitted.predict(X)).ravel()
            elif regmodel == Parameters.RegressionModel.Logit:
                return fitted.predict_proba(X)[:, 1]
            else:
                #   y was fit as a 1-column DataFrame (2D), so
                #       LinearRegression.predict() returns shape (n, 1) -
                #       ravel to 1D.
                return np.asarray(fitted.predict(X)).ravel()

        #   cv_folds: donors and recipients predicted by fold models (see
        #       CrossFit and Parameters._tabular_ml_params's cv_folds). The
        #       model fit on all donors (above) still supplies df_betas, the
        #       group fit and leaf matching.
        cv_folds = fold_count(
            self.variable.parameters.get("cv_folds", 0), df_model, self.variable.impute_var
        )
        use_folds = bool(cv_folds) and cv_folds > 1
        if use_folds:
            self.logging.info(f"     cv_folds={cv_folds}: predictions from {cv_folds} fold models")

        def _fixed_part(fit: dict, same_folds: CrossFit | None = None) -> tuple[np.ndarray, np.ndarray]:
            """
            The donors' and recipients' predictions from the model itself,
            without any group intercepts. Adds the fit's cross_fit, if any.
            """
            model = fit["model"]
            fit["cross_fit"] = None
            if use_folds:
                fit["cross_fit"] = CrossFit(
                    cv_folds, safe_height(df_model), df_impute, self.index, same_folds=same_folds
                )

                def _fit_fold(train_mask):
                    #   fit_factory/y_for_fit/fit_sample_weight are whatever
                    #       the main fit used (with group_levels: the target
                    #       net of the group intercepts), so cv_folds and
                    #       group_levels combine consistently.
                    fold_model = fit["fit_factory"]()
                    fold_model.fit(
                        X=df_model_mm.filter(train_mask),  # noqa: F821
                        y=fit["y_for_fit"].filter(train_mask),
                        **(
                            {}
                            if fit["fit_sample_weight"] is None
                            else {"sample_weight": fit["fit_sample_weight"][train_mask]}
                        ),
                    )
                    return fold_model

                p_model, p_impute = fit["cross_fit"].fit(
                    _fit_fold,
                    lambda m, mask: _predict_raw(m, df_model_mm.filter(mask)),  # noqa: F821
                    lambda m, mask: _predict_raw(m, df_impute_mm.filter(mask)),  # noqa: F821
                )
                p_model = self._average_over_tied_rows(p_model, df_model_mm)  # noqa: F821
            elif (
                getattr(model, "oob_prediction_", None) is not None
                and regmodel != Parameters.RegressionModel.Logit
            ):
                #   Bagged ensembles fit with oob_score=True (RandomForest()'s
                #       default) - each donor predicted only by trees that
                #       never saw it, the same honest donor-pool prediction
                #       cv_folds gives, at no extra cost. See
                #       Parameters.RandomForest()'s parameters docstring.
                self.logging.info(
                    "     Donor pool prediction from out-of-bag predictions, "
                    "not the in-sample fit"
                )
                p_model = self._average_over_tied_rows(
                    np.asarray(model.oob_prediction_, dtype=float).ravel(),
                    df_model_mm,  # noqa: F821
                )
            else:
                p_model = _predict_raw(model, df_model_mm)  # noqa: F821
            if not use_folds:
                p_impute = _predict_raw(model, df_impute_mm)  # noqa: F821
            return p_model, p_impute

        def _predictions(fit: dict, same_folds: CrossFit | None = None) -> tuple[np.ndarray, np.ndarray]:
            """The donors' and recipients' predictions from a _fit()."""
            p_model, p_impute = fit.pop("fixed_part", None) or _fixed_part(fit, same_folds)
            if group_levels:
                #   Donors get their groups' posterior MEAN intercepts and
                #       recipients a posterior DRAW - the same split as mice's
                #       pmm (point estimates for donors, drawn parameters for
                #       recipients), so the imputations carry the uncertainty in
                #       the group effects. A recipient in a group with no donors
                #       gets a draw from the group-effect distribution itself.
                fit["add_groups"] = self._group_effects_by_row(df_impute, fit["u_impute"])
                p_model = p_model + fit["u_model"]
                p_impute = p_impute + fit["u_impute"]
                if regmodel == Parameters.RegressionModel.Logit:
                    p_model = 1.0 / (1.0 + np.exp(-p_model))
                    p_impute = 1.0 / (1.0 + np.exp(-p_impute))
            return np.asarray(p_model, dtype=float), np.asarray(p_impute, dtype=float)

        first = _fit(0)
        model = first["model"]

        #   Linear models (OLS/Logit) expose coef_/intercept_ - report
        #       those as before. Tree/ensemble estimators don't have
        #       linear coefficients but usually expose
        #       feature_importances_ instead; fall back to that, or an
        #       empty table if the estimator exposes neither.
        if hasattr(model, "coef_"):
            coef = model.coef_[0] if np.ndim(model.coef_) > 1 else model.coef_
            intercept = (
                model.intercept_[0]
                if np.ndim(model.intercept_) > 0
                else model.intercept_
            )
            df_betas = pl.DataFrame(
                dict(
                    Variable=safe_columns(df_model_mm) + ["_Intercept_"],
                    Beta=[float(vali) for vali in list(coef) + [float(intercept)]],
                )
            )
        elif hasattr(model, "feature_importances_"):
            df_betas = pl.DataFrame(
                dict(
                    Variable=safe_columns(df_model_mm),
                    Beta=[float(vali) for vali in model.feature_importances_],
                )
            )
        else:
            df_betas = pl.DataFrame(dict(Variable=[], Beta=[]))

        fits = {}
        predict_model, predict_impute = {}, {}
        for i, column in enumerate(prediction_columns(match_on)):
            if i > 0:
                self.logging.info(f"     The model for match_on[{i}]: {match_on[i]}")
            same_folds = None if i == 0 else first["cross_fit"]
            fits[column] = first if i == 0 else _fit(i, same_folds)
            predict_model[column], predict_impute[column] = _predictions(fits[column], same_folds)
        predict_model, predict_impute = pl.DataFrame(predict_model), pl.DataFrame(predict_impute)

        #   error=ErrorDraw.leaf (RandomForest()/XGBoost()/CatBoost()/
        #       SklearnModel() only - see ErrorDraw.leaf's docstring)
        #       donates by tree leaf co-occurrence instead of PMM's
        #       knearest-on-scalar-yhat. The leaf ids only make sense
        #       from THIS fitted model against THIS model matrix, both
        #       still in scope here (and about to be deleted below), so
        #       extract them now and persist as a plain column -
        #       _regression_draw_errors's leaf branch reads it back out
        #       after _run_regression returns.
        if errordraw == Parameters.ErrorDraw.leaf:
            self.logging.info(
                "     Extracting leaf indices for leaf-based donor matching"
            )
            if group_levels:
                #   The model above was fit net of the group intercepts, so
                #       its leaves only describe X - matching on them would
                #       ignore the groups and donate the DONOR's group
                #       effect. Instead, grow a second forest, for matching
                #       only, on the model's variables plus the group
                #       intercept (donors: posterior mean; recipients: their
                #       draw), against the observed y - its leaves then
                #       reflect X and the group, each in proportion to how
                #       much it predicts y, as pmm's match on the prediction
                #       does. The donors' intercepts are in-sample, as pmm's
                #       are (a leave-one-out version, tried, made donors'
                #       and recipients' intercepts different quantities and
                #       matched worse for small groups).
                self.logging.info(
                    "     group_levels: matching on a second forest grown on "
                    "the model's variables plus the group intercept"
                )
                u_col = "___group_intercept___"
                X_match_model = df_model_mm.with_columns(
                    pl.Series(u_col, first["u_model"], dtype=pl.Float64)
                )
                X_match_impute = df_impute_mm.with_columns(
                    pl.Series(u_col, first["u_impute"], dtype=pl.Float64)
                )
                match_forest = first["fit_factory"]()
                match_forest.fit(
                    X=X_match_model,
                    y=df_model[self.variable.impute_var].cast(pl.Float64).to_numpy(),
                    **(
                        {}
                        if first["fit_sample_weight"] is None
                        else {"sample_weight": first["fit_sample_weight"]}
                    ),
                )
                leaf_model = extract_leaf_indices(match_forest, X_match_model)
                leaf_impute = extract_leaf_indices(match_forest, X_match_impute)
                del X_match_model, X_match_impute
            else:
                leaf_model = extract_leaf_indices(model, df_model_mm)
                leaf_impute = extract_leaf_indices(model, df_impute_mm)
            df_model = df_model.with_columns(pl.Series("___leaf_ids___", leaf_model))
            df_impute = df_impute.with_columns(pl.Series("___leaf_ids___", leaf_impute))

        #   Predictions for later within-unit rounds' recipients, from this
        #       fit (see _draw_rounds) - same matrix, columns aligned to the fit's
        fitted_columns = df_model_mm.columns
        df_model_fit = df_model

        def _rows_mm(rows_pl: pl.DataFrame) -> pl.DataFrame:
            mm_model, mm_rows, _ = self._build_model_matrix(
                df_model=df_model_fit, df_impute=rows_pl, formula=formula,
                min_n_x_var=min_n_x_var,
            )
            if prepare_data is not None:
                mm_model, mm_rows = prepare_data(mm_model, mm_rows)
            return mm_rows.with_columns(
                [pl.lit(0).alias(ci) for ci in fitted_columns if ci not in mm_rows.columns]
            ).select(fitted_columns)

        def _predict_recipients(rows):
            nw_rows = NarwhalsType(rows)
            rows_pl = nw_rows.to_polars().lazy().collect()
            mm_rows = _rows_mm(rows_pl)
            predictions = []
            for column, fit in fits.items():
                if fit["cross_fit"] is not None:
                    #   Each recipient by its own fold model, as in the first round
                    prediction = fit["cross_fit"].predict_rows(
                        rows_pl, lambda m, r: _predict_raw(m, _rows_mm(r))
                    )
                else:
                    prediction = _predict_raw(fit["model"], mm_rows)
                if group_levels:
                    prediction = prediction + fit["add_groups"](rows_pl)
                    if regmodel == Parameters.RegressionModel.Logit:
                        prediction = 1.0 / (1.0 + np.exp(-prediction))
                predictions.append(pl.Series(column, np.asarray(prediction, dtype=float)))
            leaves, X_leaves = model, mm_rows
            if group_levels and errordraw == Parameters.ErrorDraw.leaf:
                u = first["add_groups"](rows_pl)
                leaves, X_leaves = match_forest, mm_rows.with_columns(pl.Series(u_col, u, dtype=pl.Float64))
            out = rows_pl.with_columns(predictions)
            if errordraw == Parameters.ErrorDraw.leaf:
                out = out.with_columns(
                    pl.Series("___leaf_ids___", extract_leaf_indices(leaves, X_leaves))
                )
            return nw_rows.from_polars(out)

        self._predict_recipients = _predict_recipients

        del df_model_mm
        del df_impute_mm

        if group_levels:
            #   Handed back to regression() keyed by GROUP (one row per
            #       group_levels combination), not by row, to persist into
            #       the working df: next iteration starts its backfitting
            #       from these posterior means. The prior iteration's copy
            #       has been consumed - drop it so a stale value can't ride
            #       along downstream.
            df_group_intercepts = nw_model.from_polars(self._all_group_intercepts(fits.values()))
            df_model = drop_if_exists(df_model, prior_intercept_cols)
            df_impute = drop_if_exists(df_impute, prior_intercept_cols)
        else:
            df_group_intercepts = None

        df_model = pl.concat([df_model, predict_model], how="horizontal")
        df_impute = pl.concat([df_impute, predict_impute], how="horizontal")

        r_2 = (
            df_model.select(pl.corr(self.variable.impute_var, "___prediction")).item(
                0, 0
            )
            ** 2
        )

        self.logging.info(f"R2 = {r_2:0.4f}")
        print_longer_table(drb_round_table(df_betas), logging=self.logging)

        df_model = nw_model.from_polars(df_model)
        df_impute = nw_impute.from_polars(df_impute)
        df_betas = nw_model.from_polars(df_betas)

        return (df_model, df_impute, df_betas, df_group_intercepts)

    ##########################################################
    ##########################################################
    #   HELPERS - Regression - END
    ##########################################################
    ##########################################################

    ##########################################################
    ##########################################################
    #   HELPERS - Two-sample regression - START
    ##########################################################
    ##########################################################

    def _two_sample_quantile_stat_names(
        self, continuous_qtiles_y_cuts: list[float]
    ) -> list[str]:
        """
        Deterministic "q{pct}" stat/column names for continuous
        two-sample regression's per-bin quantile levels (0-1 scale in,
        e.g. "q10" out) - shared by every place that needs to agree on
        these names: the StatCalculator request that builds the
        distribution table, its persisted CSV column headers, and the
        join/select used to read them back at draw time (in the same run
        or reloaded from a saved model, where continuous_qtiles_y_cuts
        itself is read back from meta.json first, keeping this
        deterministic across runs too).
        """
        return [quantile_column(f"q{a * 100:g}") for a in continuous_qtiles_y_cuts]

    def _two_sample_min_n_x_var(
        self, df_model_pl: pl.DataFrame, predictors: list[str], min_n_x_var: int
    ) -> list[str]:
        """
        Restrict predictors to those with more than min_n_x_var non-zero
        observations in the model sample - same disclosure-avoidance
        restriction _build_model_matrix applies for every other
        regression-shaped modeltype, ported here since
        two_sample_regression() fits its own model directly rather than
        going through _build_model_matrix/_run_regression.
        """
        self.logging.info(
            f"        Restricting to X variables with more than "
            f"{min_n_x_var} observations != 0"
        )
        if not predictors:
            return []
        sc = StatCalculator(
            df=df_model_pl,
            statistics=Statistics(stats=["n|not0"], columns=predictors),
            display=False,
            round_output=False,
        )
        df_n_not0 = nw.from_native(sc.df_estimates).lazy().collect().to_native()
        kept = df_n_not0.filter(pl.col("n (not 0)") >= min_n_x_var)[
            "Variable"
        ].to_list()
        dropped = df_n_not0.filter(pl.col("n (not 0)") < min_n_x_var)[
            "Variable"
        ].to_list()
        if dropped:
            self.logging.info(f"            Dropping {dropped}")
        #   Keep predictors' own order (StatCalculator's Variable column
        #       order need not match it) - feeds df_betas'/the persisted
        #       model's predictor order below.
        kept_set = set(kept)
        return [v for v in predictors if v in kept_set]

    def _two_sample_fit(
        self,
        df_model_pl: pl.DataFrame,
        df_impute_pl: pl.DataFrame,
        predictors: list[str],
        categories: dict[str, list[str]],
        regmodel: Parameters.RegressionModel,
    ) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
        """
        Fit a plain OLS/Logit on df_model_pl's raw predictor columns, with
        an effect for each category of those in categories (see
        utilities/category_effects.py), and predict for both df_model_pl
        and df_impute_pl.
        Deliberately NOT _run_regression - that carries cv_folds/
        group_levels/leaf machinery for same-run donor matching that
        two-sample regression has no use for (it always draws from an
        aggregated per-bin distribution, never donates a row), and its
        model matrix construction goes through ModelSpec, whose fitted
        encoding can't be saved as plain CSV/JSON.

        Returns (df_betas, predict_model, predict_impute) - df_betas has
        Variable/Beta columns (predictor names plus "_Intercept_"), same
        convention _run_regression's own df_betas uses.
        """
        numbers = [v for v in predictors if v not in categories]
        #   (a Logit has a small penalty, so it can have every category's column)
        every_category = regmodel == Parameters.RegressionModel.Logit

        def _matrix(df_pl: pl.DataFrame) -> np.ndarray:
            if not categories:
                return df_pl.select(numbers).to_numpy()
            columns = [df_pl[v].cast(pl.Float64).to_numpy() for v in numbers]
            for vari, found in categories.items():
                own = category_effects.indicators(df_pl[vari], found)
                columns.append(own if every_category else category_effects.from_average(own))
            return np.column_stack(columns)

        X_model = _matrix(df_model_pl)
        X_impute = _matrix(df_impute_pl)
        y_model = df_model_pl[self.variable.impute_var].to_numpy()

        if regmodel == Parameters.RegressionModel.OLS:
            from sklearn.linear_model import LinearRegression

            model = LinearRegression()
        elif regmodel == Parameters.RegressionModel.Logit:
            model = _logit()
        else:
            message = (
                f"TwoSampleRegression: unsupported model {regmodel} - "
                f"only OLS/Logit are supported."
            )
            self.logging.error(message)
            raise ValueError(message)

        fit_kwargs = {}
        if self.weight != "":
            fit_kwargs["sample_weight"] = df_model_pl[self.weight].to_numpy()

        model.fit(X_model, y_model, **fit_kwargs)

        coef = model.coef_[0] if np.ndim(model.coef_) > 1 else model.coef_
        intercept = (
            model.intercept_[0] if np.ndim(model.intercept_) > 0 else model.intercept_
        )
        names, betas = list(numbers), list(coef[: len(numbers)])
        at = len(numbers)
        for vari, found in categories.items():
            n = len(found) if every_category else max(len(found) - 1, 0)
            effects = coef[at : at + n]
            at += n
            names.extend(category_effects.coefficient_name(vari, c) for c in found)
            betas.extend(effects if every_category or not found else category_effects.with_last(effects))
        df_betas = pl.DataFrame(
            {
                "Variable": names + ["_Intercept_"],
                "Beta": [float(v) for v in betas] + [float(intercept)],
            }
        )

        if regmodel == Parameters.RegressionModel.Logit:
            predict_model = model.predict_proba(X_model)[:, 1]
            predict_impute = model.predict_proba(X_impute)[:, 1]
        else:
            predict_model = model.predict(X_model)
            predict_impute = model.predict(X_impute)

        return (df_betas, predict_model, predict_impute)

    def _two_sample_check_categories(
        self,
        df_impute_pl: pl.DataFrame,
        predictors: list[str],
        categories: dict[str, list[str]],
        left_out: list[str],
        in_other_file: bool = False,
    ) -> None:
        """
        Whether the recipients' categories are all in the model. If not, it's a
        mistake in another file, unless min_n_x_var left some out (their names
        aren't saved). Otherwise they get the average category's effect.
        """
        for vari in predictors:
            column = df_impute_pl[vari]
            if vari not in categories:
                if in_other_file and column.dtype in (pl.String, pl.Categorical, pl.Enum):
                    message = (
                        f"{self.variable.impute_var}: {vari} is text, and it was a number in the file that "
                        "TwoSampleRegression's model was saved from"
                    )
                    self.logging.error(message)
                    raise ValueError(message)
                continue
            found = category_effects.as_text(column).unique().to_list()
            if not (unknown := sorted(set(found) - set(categories[vari]))):
                continue
            some = f"{unknown[:10]}{' and others' if len(unknown) > 10 else ''}"
            if in_other_file and vari not in left_out:
                message = (
                    f"{self.variable.impute_var}: {vari} has {some}, which nobody had in the file that "
                    f"TwoSampleRegression's model was saved from. Its categories there: {categories[vari][:50]}. "
                    "Change them to one of those"
                )
                self.logging.error(message)
                raise ValueError(message)
            why = "too few people have (min_n_x_var)" if vari in left_out else "nobody with an answer has"
            self._warn(
                f"{self.variable.impute_var}: {vari} has {some}, which {why}. They're imputed as the average "
                f"category of {vari}"
            )

    def _two_sample_predict(
        self,
        df_pl: pl.DataFrame,
        predictors: list[str],
        categories: dict[str, list[str]],
        df_betas: pl.DataFrame,
        regmodel: Parameters.RegressionModel,
    ) -> np.ndarray:
        """
        Reconstruct yhat purely from a persisted betas table (Variable/
        Beta, "_Intercept_" for the intercept) and df_pl's own raw
        predictor columns - the load_from_save path's equivalent of
        _two_sample_fit's prediction, with no fitted sklearn model or
        model sample involved at all.
        """
        intercept = df_betas.filter(pl.col("Variable") == "_Intercept_")["Beta"][0]
        xb = pl.lit(intercept)
        betas = dict(df_betas.select("Variable", "Beta").iter_rows())
        for vari in predictors:
            if vari not in categories:
                xb = xb + pl.col(vari) * betas[vari]

        #   (with_columns: only an intercept would be one row in a select)
        prediction = df_pl.with_columns(xb.alias("___prediction"))["___prediction"]
        for vari, found in categories.items():
            effects = np.array([betas[category_effects.coefficient_name(vari, c)] for c in found], dtype=float)
            prediction = prediction + category_effects.indicators(df_pl[vari], found) @ effects
        if regmodel == Parameters.RegressionModel.Logit:
            prediction = 1 / (1 + (-prediction).exp())

        return prediction.to_numpy()

    def _two_sample_cuts(
        self,
        df_model_pl: pl.DataFrame,
        bins: int,
        percentile_cuts: list[float],
        path_save: str,
        save_percentile_cuts: bool,
        round_digits: int,
    ) -> list[float]:
        """
        Percentile cut points on the model sample's ___prediction, either
        `bins` evenly-spaced ones or explicit percentile_cuts - rounded
        (DRB-style, round_digits) here, before anything else uses them,
        since the STRING bin labels _two_sample_apply_bins derives from
        these values are what both the distribution table and (if
        path_save is set) the persisted cuts.csv key off of - rounding
        cuts AFTER binning/persisting would silently desync
        distribution.csv's labels from cuts.csv's values, breaking the
        join on reload.

        When save_percentile_cuts, freezes the (already-rounded) cuts the
        first time they're computed under
        path_save/{impute_var}_cuts.csv and reuses that same set on every
        later call (e.g. across SRMI's repeated iterations) instead of
        recomputing fresh each time - keeps disclosure-reviewed bin
        boundaries stable while the regression and distribution still
        refit every call. Independent of load_from_save, which freezes
        everything (including the fit itself).
        """
        cuts_path = (
            os.path.normpath(f"{path_save}/{self.variable.impute_var}_cuts.csv")
            if path_save != ""
            else ""
        )
        if save_percentile_cuts and cuts_path != "" and os.path.isfile(cuts_path):
            self.logging.info(
                f"     Reusing frozen percentile cutoffs from {cuts_path}"
            )
            return pl.read_csv(cuts_path)["cut"].to_list()

        cut_pcts = (
            list(percentile_cuts)
            if percentile_cuts
            else [i * 100 / bins for i in range(1, bins)]
        )
        stats = [quantile_column(f"q{cuti:g}") for cuti in cut_pcts]
        sc = StatCalculator(
            df=df_model_pl,
            statistics=Statistics(stats=stats, columns=["___prediction"]),
            weight=self.weight,
            round_output=False,
            display=False,
        )
        df_est = nw.from_native(sc.df_estimates).lazy().collect().to_native()
        cuts = sorted(set(df_est.select(stats).row(0)))
        if round_digits > 0:
            cuts = sorted(
                set(
                    drb_round_table(pl.DataFrame({"cut": cuts}), digits=round_digits)[
                        "cut"
                    ].to_list()
                )
            )

        if save_percentile_cuts and cuts_path != "":
            create_folders_if_needed([path_save])
            pl.DataFrame({"cut": cuts}).write_csv(cuts_path)
            self.logging.info(f"     Froze percentile cutoffs to {cuts_path}")

        return cuts

    def _two_sample_apply_bins(
        self, df_pl: pl.DataFrame, cuts: list[float]
    ) -> pl.DataFrame:
        """
        Bin ___prediction into cuts's percentile groups. Cast straight to
        a plain string label (e.g. "(3, 6]") rather than leaving it as a
        Categorical/using .to_physical() - a Categorical's physical codes
        are assigned in first-ENCOUNTER order within each .cut() call,
        not bin-rank order, so they aren't comparable/joinable across the
        separate calls this makes for df_model/df_impute/a reloaded
        recipient sample (each with its own row order). The string label
        is a deterministic function of cuts alone, so it's stable and
        directly joinable/CSV-round-trippable across all of them.
        """
        return df_pl.with_columns(
            pl.col("___prediction")
            .cut(breaks=cuts, left_closed=False)
            .cast(pl.String)
            .alias("___prediction_cat")
        )

    def _two_sample_distribution_boolean(
        self, df_model_pl: pl.DataFrame, bin_by: list[str], include_n: bool = False
    ) -> pl.DataFrame:
        """
        Per (bin_by, ___prediction_cat) P(impute_var=1), for a Bernoulli
        draw - the boolean-impute_var equivalent of
        _two_sample_build_distribution's continuous quantile table.
        include_n also carries each cell's raw (unweighted) record count
        through as "n" - see save_disclosure_support's docstring on
        Parameters.TwoSampleRegression().
        """
        stats = ["mean", "n"] if include_n else ["mean"]
        sc = StatCalculator(
            df=df_model_pl.filter(pl.col(self.variable.impute_var).is_not_null()),
            statistics=Statistics(stats=stats, columns=[self.variable.impute_var]),
            by={"q": bin_by + ["___prediction_cat"]},
            weight=self.weight,
            round_output=False,
            display=False,
        )
        df_est = nw.from_native(sc.df_estimates).lazy().collect().to_native()
        return df_est.drop("Variable").rename({"mean": "p_hat"})

    def _two_sample_quantile_distribution(
        self,
        df_model_pl: pl.DataFrame,
        y_col: str,
        stats: list[str],
        bin_by: list[str],
        interval_adjustment: float = 1.0,
        include_n: bool = False,
    ) -> pl.DataFrame:
        """
        Per (bin_by, ___prediction_cat) empirical quantile table of y_col
        (Census-style linear interpolation - see
        Statistics(quantile_interpolated=True)). The interpolation
        interval is derived from df_model_pl's own spread (half the std,
        or 1/500th of the range, whichever is smaller) - if any requested
        quantile comes back null (interval too coarse relative to how
        sparse a bin is), halve it and retry (up to 20 times, then an
        error: the bins are too small), same recursive fallback
        _draw_interpolated_percentiles's callers already rely on
        elsewhere in this file for LightGBM's quantile draws. include_n
        also carries each cell's raw (unweighted) record count through as
        "n" - see save_disclosure_support's docstring on
        Parameters.TwoSampleRegression().
        """
        c_y = pl.col(y_col)
        std = df_model_pl.select(c_y.std())[0, 0] or 0.0
        span = df_model_pl.select(c_y.max() - c_y.min())[0, 0] or 0.0
        #   max(..., 1e-9): a completely degenerate bin (every value
        #       identical) gives std=span=0 - floor the interval rather
        #       than pass 0 into the interpolated-quantile machinery.
        interval = max(interval_adjustment * min(std / 2, span / 500), 1e-9)

        stats_request = stats + ["n"] if include_n else stats
        sc = StatCalculator(
            df=df_model_pl,
            statistics=Statistics(
                stats=stats_request,
                columns=[y_col],
                quantile_interpolated=True,
                quantile_interpolated_interval=interval,
            ),
            by={"q": bin_by + ["___prediction_cat"]},
            weight=self.weight,
            round_output=False,
            display=False,
        )
        df_est = nw.from_native(sc.df_estimates).lazy().collect().to_native()

        #   Only the quantile stats themselves can legitimately come back
        #       null (interval too coarse) - "n" never does.
        any_missing = (
            df_est.select(pl.any_horizontal(pl.col(stats).is_null())).to_series().any()
        )
        if any_missing and interval_adjustment < 2**-20:
            #   Not the interval: the interpolation needs 10 observations
            #       between points (a disclosure rule), however fine it is
            n_smallest = (
                df_model_pl.group_by(bin_by + ["___prediction_cat"]).len()["len"].min()
            )
            message = (
                f"{self.variable.impute_var}: too few observations per bin for "
                f"TwoSampleRegression's quantiles (the smallest has {n_smallest}) - "
                f"use fewer bins=, bin_by= or continuous_qtiles_y_cuts="
            )
            logger.error(message)
            raise ValueError(message)
        if any_missing:
            self.logging.info(
                f"     two_sample_regression: a quantile came back null - "
                f"halving the interpolation interval to "
                f"{interval_adjustment / 2} and retrying"
            )
            return self._two_sample_quantile_distribution(
                df_model_pl=df_model_pl,
                y_col=y_col,
                stats=stats,
                bin_by=bin_by,
                interval_adjustment=interval_adjustment / 2,
                include_n=include_n,
            )

        return df_est.drop("Variable")

    def _two_sample_build_distribution(
        self,
        df_model_pl: pl.DataFrame,
        y_col: str,
        stats: list[str],
        bin_by: list[str],
        interpolate_by_bin: bool,
        include_n: bool = False,
    ) -> pl.DataFrame:
        """
        Dispatches to _two_sample_quantile_distribution either once,
        globally (the interpolation interval is derived from the WHOLE
        model sample's spread, then reused for every bin's own quantile
        calculation), or once per ___prediction_cat bin (each bin gets an
        interval derived from just its own spread - more accurate when
        bins vary a lot, at the cost of one StatCalculator call per bin).
        Either way, the actual per-bin (and per-bin_by) grouping happens
        inside _two_sample_quantile_distribution itself.
        """
        if not interpolate_by_bin:
            return self._two_sample_quantile_distribution(
                df_model_pl=df_model_pl,
                y_col=y_col,
                stats=stats,
                bin_by=bin_by,
                include_n=include_n,
            )

        bin_ids = df_model_pl["___prediction_cat"].unique().sort().to_list()
        parts = [
            self._two_sample_quantile_distribution(
                df_model_pl=df_model_pl.filter(pl.col("___prediction_cat") == bini),
                y_col=y_col,
                stats=stats,
                bin_by=bin_by,
                include_n=include_n,
            )
            for bini in bin_ids
        ]
        return pl.concat(parts, how="diagonal")

    def _two_sample_n_at_cuts(
        self, predictions_pl: pl.DataFrame, cuts: list[float], round_digits: int
    ) -> pl.DataFrame:
        """
        For save_disclosure_support: how many records (pooled across the
        model AND recipient samples - both matter for reviewing whether a
        cutoff sits on top of a heaped/rounded value) land EXACTLY on
        each bin cutoff, after the same DRB rounding applied to the
        cutoffs themselves - relevant when the underlying data has
        heaping/rounding that could pile many records onto one boundary.
        """
        col = predictions_pl.select("___prediction")
        if round_digits > 0:
            col = drb_round_table(col, digits=round_digits)
        exprs = [
            (pl.col("___prediction") == cuti).sum().alias(f"n_at_{i}")
            for i, cuti in enumerate(cuts)
        ]
        counts = list(col.select(exprs).row(0))
        return pl.DataFrame({"cut": cuts, "n_at_cut": counts})

    def _two_sample_save(
        self,
        path_save: str,
        predictors: list[str],
        categories: dict[str, list[str]],
        categories_left_out: list[str],
        df_betas: pl.DataFrame,
        regmodel: Parameters.RegressionModel,
        cuts: list[float],
        df_distribution: pl.DataFrame,
        bin_by: list[str],
        is_boolean: bool,
        draw_error: bool,
        continuous_qtiles_y_cuts: list[float],
        bin_counts: pl.DataFrame | None = None,
        n_at_cuts: pl.DataFrame | None = None,
    ) -> None:
        """
        Persist everything two_sample_regression() needs to impute a
        SEPARATE sample later with no access to this run's model sample -
        plain CSV/JSON files in a variable-specific folder
        (path_save/{impute_var}/), never pickle (not reliably portable
        across machines/environments/library versions) and never a
        bundled archive either - a reviewer should be able to open any
        one file directly, without an extraction step first. See
        Parameters.TwoSampleRegression()'s docstring.

        bin_counts/n_at_cuts are the optional disclosure-review audit
        trail (save_disclosure_support) - written as extra files in the
        same folder when given, never required to reload/impute later
        (see _two_sample_load, which doesn't read them back at all -
        they're for a human reviewer to open directly).
        """
        var_path = os.path.normpath(f"{path_save}/{self.variable.impute_var}")
        create_folders_if_needed([var_path])

        meta = {
            "impute_var": self.variable.impute_var,
            "predictors": list(predictors),
            "categories": categories,
            "categories_left_out": categories_left_out,
            "model": regmodel.name,
            "bin_by": list(bin_by),
            "is_boolean": is_boolean,
            "draw_error": draw_error,
            "continuous_qtiles_y_cuts": list(continuous_qtiles_y_cuts),
        }
        with open(f"{var_path}/meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        df_betas.write_csv(f"{var_path}/betas.csv")
        pl.DataFrame({"cut": cuts}).write_csv(f"{var_path}/cuts.csv")
        df_distribution.write_csv(f"{var_path}/distribution.csv")
        if bin_counts is not None:
            bin_counts.write_csv(f"{var_path}/disclosure_support_bin_counts.csv")
        if n_at_cuts is not None:
            n_at_cuts.write_csv(f"{var_path}/disclosure_support_n_at_cuts.csv")

        self.logging.info(f"     Saved two-sample regression model to {var_path}")

    def _two_sample_load(self, path_load: str) -> dict:
        """
        Read back a model previously persisted by _two_sample_save - no
        access to (or knowledge of) the original model sample needed.
        """
        var_path = os.path.normpath(f"{path_load}/{self.variable.impute_var}")
        if not os.path.isdir(var_path):
            message = (
                f"{self.variable.impute_var}: TwoSampleRegression's "
                f"load_from_save is True, but no saved model found at "
                f"{var_path}."
            )
            self.logging.error(message)
            raise FileNotFoundError(message)

        with open(f"{var_path}/meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        df_betas = pl.read_csv(f"{var_path}/betas.csv")
        cuts = pl.read_csv(f"{var_path}/cuts.csv")["cut"].to_list()
        df_distribution = pl.read_csv(f"{var_path}/distribution.csv")
        #   Models saved by 0.4.2 and before have "q97.5" for "q97_5"
        df_distribution = df_distribution.rename(
            {
                name: quantile_column(name)
                for name in [f"q{a * 100:g}" for a in meta["continuous_qtiles_y_cuts"] or []]
                if name in df_distribution.columns
            }
        )

        self.logging.info(f"     Loaded two-sample regression model from {var_path}")

        return {
            "predictors": meta["predictors"],
            #   (not in models saved by 0.6.0 and before)
            "categories": meta.get("categories", {}),
            "categories_left_out": meta.get("categories_left_out", []),
            "model": Parameters.RegressionModel[meta["model"]],
            "bin_by": meta["bin_by"],
            "is_boolean": meta["is_boolean"],
            "draw_error": meta["draw_error"],
            "continuous_qtiles_y_cuts": meta["continuous_qtiles_y_cuts"],
            "betas": df_betas,
            "cuts": cuts,
            "distribution": df_distribution,
        }

    ##########################################################
    ##########################################################
    #   HELPERS - Two-sample regression - END
    ##########################################################
    ##########################################################

    ##########################################################
    ##########################################################
    #   HELPERS - Hot Deck/Stat Match - START
    ##########################################################
    ##########################################################

    #   A dummy constant column substituted in for a genuinely empty match
    #       key (see _substitute_empty_match_key) - not a real variable
    #       name a caller could plausibly collide with.
    _NO_MATCH_KEY_COL = "___no_match_key___"

    def _substitute_empty_match_key(
        self, df_donors: pl.DataFrame, df_recipients: pl.DataFrame, model: list[str]
    ) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
        """
        An empty match-key list means "no real match criteria at all" -
        hotdeck()/statmatch() dispatch here (with model=[]) once every
        recipient that COULD find a donor via model_list (including every
        dropped-down sequential_drop level) already has one, for whoever's
        still left over, so they get "just find ANY donor, fully at random"
        instead of staying unmatched forever. The existing group_by()/
        join()-on-model machinery in _hotdeck_random/_statmatch_merge
        doesn't handle an empty `model` correctly on its own (an empty
        group_by() key loses donor identity, and _statmatch_merge's own
        model[-1] lookup crashes outright) - substitute a constant dummy
        column instead, so that machinery runs completely unchanged, just
        grouping everyone into one pool. Warns every time this actually
        gets used, since every recipient matched this way got a donor with
        no similarity guarantee at all - it's a guaranteed-to-succeed last
        resort, not something to reach for routinely.

        A non-empty model is returned unchanged (a no-op for the normal
        case) - callers should always route `model` through this before
        using it, rather than only calling it conditionally.
        """
        if len(model) > 0:
            return df_donors, df_recipients, model

        self._warn(
            f"     Matching {self.variable.impute_var} with NO match key at "
            f"all - donor(s) will be picked fully at random, with no "
            f"similarity guarantee. This is the intended last-resort "
            f"fallback (Parameters.HotDeck's sequential_drop, or an "
            f"explicitly empty model_list entry) - if you weren't expecting "
            f"to reach it, check your match variables."
        )
        df_donors = df_donors.with_columns(pl.lit(1).alias(self._NO_MATCH_KEY_COL))
        df_recipients = df_recipients.with_columns(
            pl.lit(1).alias(self._NO_MATCH_KEY_COL)
        )
        return df_donors, df_recipients, [self._NO_MATCH_KEY_COL]

    def _apply_hotdeck_statmatch_result(
        self,
        df: IntoFrameT,
        df_donors: IntoFrameT,
        df_matched: IntoFrameT,
        donate_vars: list[str],
        nToMatch: int,
    ) -> IntoFrameT:
        """
        Shared HotDeck/StatMatch post-processing after one matching pass
        (a single _hotdeck_random/_statmatch_merge call, for one model
        level, or for the final fully-random fallback) - logs the match
        share, merges donated values onto df, and logs the most common
        donors. Returns df unchanged if nothing matched this pass.
        """
        nMatched = safe_height(df_matched)
        shareMatched = nMatched / nToMatch
        self.logging.info("     Matches")
        self.logging.info(f"          obs =   {nMatched:,.0f}")
        self.logging.info(f"          share = {shareMatched:.4f}")

        if nMatched > 0:
            self._post_impute_statistics(
                df_model=df_donors,
                df_impute=df_matched,
                donate_vars=donate_vars,
            )

            df = self._merge_imputes_to_df(
                df_imputed=df_matched, df=df, merge_list=donate_vars
            )

            self.logging.info("     Most common matches: ")
            index_renamed = [f"donor_{vari}" for vari in self.index]
            df_matchcount = (
                nw.from_native(
                    calculate_by(
                        df=(
                            nw.from_native(df_matched)
                            .with_columns(nw.lit(1).alias("nDonors"))
                            .to_native()
                        ),
                        column_stats={"nDonors": ["count"]},
                        by=index_renamed,
                        no_suffix=True,
                    )
                )
                .sort(["nDonors"], descending=True)
                .to_native()
            )
            self.logging.info(
                nw.from_native(df_matchcount).head(5).lazy().collect().to_native()
            )
        self.logging.info("\n\n")
        return df

    def _match_remaining_at_random(
        self,
        df: IntoFrameT,
        df_donors: IntoFrameT,
        df_recipients: IntoFrameT,
        donate_vars: list[str],
        nToMatch: int,
        match_fn,
    ) -> IntoFrameT:
        """
        Called after hotdeck()/statmatch() have tried every level of
        model_list (every dropped-down sequential_drop level included) -
        if any recipients are STILL unmatched at that point, dispatch them
        to a fully random match (via match_fn, with model=[]; see
        _substitute_empty_match_key) rather than leaving them unmatched.
        No-op if df_recipients is already empty.
        """
        if safe_height(df_recipients) == 0:
            return df

        self.current_by = []
        self.logging.info("     Matching on: [] (fully random fallback)")
        [df_matched, df_recipients] = match_fn(
            df_donors=df_donors,
            df_recipients=df_recipients,
            donate_vars=donate_vars,
            model=[],
        )
        return self._apply_hotdeck_statmatch_result(
            df=df,
            df_donors=df_donors,
            df_matched=df_matched,
            donate_vars=donate_vars,
            nToMatch=nToMatch,
        )

    def _hotdeck_random(
        self,
        df_donors: IntoFrameT,
        df_recipients: IntoFrameT,
        donate_vars: list,
        model: list,
    ) -> tuple[IntoFrameT, IntoFrameT]:
        nw_donors = NarwhalsType(df_donors)
        nw_recipients = NarwhalsType(df_recipients)
        df_donors = nw_donors.to_polars().lazy().collect()
        df_recipients = nw_recipients.to_polars().lazy().collect()

        df_donors, df_recipients, model = self._substitute_empty_match_key(
            df_donors, df_recipients, model
        )

        rng = RandomNumberGenerator()
        sort_by = model.copy() + ["___random_sort"]

        #   Find the recipients that match the donors
        #       From the donors, get a dataset with 1 observation
        #           per observed set of values for the model list
        #           When linked to df_recipients, will identify the ones
        #           that have a match
        df_donor_matches = (
            df_donors.select(model)
            .with_columns(pl.lit(1).alias("___bMatched"))
            .group_by(model)
            .head(1)
        )

        #       Split the matched table into those that have a match
        #           and those that don't
        [df_recipients, df_donor_matches] = safe_upcast_list(
            [df_recipients, df_donor_matches]
        )
        df_matched = df_recipients.join(
            df_donor_matches, on=model, how="left", nulls_equal=True, maintain_order="left"
        )

        #           Those that don't have a match
        df_unmatched = df_matched.filter(pl.col("___bMatched").is_null()).drop(
            "___bMatched"
        )

        #           Those that do
        df_matched = (
            #   ___bMatched is an int literal (pl.lit(1)), not boolean -
            #   filter() requires an actual Boolean expression, so this
            #   comparison isn't the redundant == True ruff's E712
            #   originally suggested removing; it's what makes the
            #   predicate a Boolean at all.
            df_matched.filter(pl.col("___bMatched") == 1)
            .drop("___bMatched")
            .drop([v for v in dict.fromkeys(donate_vars) if v not in self.index])
        )
        del df_donor_matches

        #   Create a variable to randomize the sort with hot deck cells
        df_matched = drop_if_exists(
            df=(
                pl.concat(
                    [
                        df_matched,
                        pl.from_numpy(
                            rng.uniform(size=safe_height(df_matched)),
                            schema={"___random_sort": pl.Float64},
                        ),
                    ],
                    how="horizontal",
                )
            ),
            columns=donate_vars,
        )

        #   Create {variable.parameters["n_hotdeck_array"]} frames to merge to
        #       recipients for hot deck
        #       This allows us to have an "array" of that many donor values carried
        #       around at all times

        #   The regular hot deck donors
        df_donors_hd = []
        #   A "warmed" set of donors to start off with for each model cell
        df_donors_warm = []

        #   Temporary columns to be created with the donor values
        fill_columns = []

        #   Everything is indexed from 0:n_hotdeck_array-1 in temporary columns
        #       In which the donor values are stored
        for hdi in range(self.variable.parameters["n_hotdeck_array"]):
            #   Polars expressions for the creation of the temp columns below
            donor_vars = [
                pl.col(vari).alias(f"donor_{vari}_{hdi}")
                for vari in (self.index + donate_vars)
            ]

            #   List of the temp donor columns
            fill_columns.extend(
                [f"donor_{vari}_{hdi}" for vari in (self.index + donate_vars)]
            )
            #   Create a dataset with variable.parameters["n_hotdeck_array"]
            #       For each group in the model to be the "warmed" hot deck values
            #       They are sorted randomly first (to pick a random "warmed" observation)
            #       Then, they're assigned a random sort of -1 (to be first in the final file)
            df_donors_warm.append(
                pl.concat(
                    [
                        df_donors,
                        pl.from_numpy(
                            rng.uniform(size=safe_height(df_donors)),
                            schema={"___random_sort": pl.Float64},
                        ),
                    ],
                    how="horizontal",
                )
                .sort(sort_by)
                .group_by(model, maintain_order=True)
                .head(1)
                .with_columns([pl.lit(-1).alias("___random_sort")] + donor_vars)
            )

            #   Create the non-warmed hot deck donor table
            df_donors_hd.append(
                self._hotdeck_donor_keys(
                    df_donors=df_donors,
                    model=model,
                    random=rng.uniform(size=safe_height(df_donors)),
                ).with_columns(donor_vars)
            )

        #   Lists for with columns to:
        #       Convert the possible donated values to arrays to draw from
        to_array = []
        #       Select donor expression (to pull the donor value)
        select_donor = []

        #   List of variables to be dropped at the end
        drop_list = []
        drop_list_donor_arrays = []

        #   For each variable to be donated
        for vari in self.index + donate_vars:
            array_vars = []

            #   For each donor in the donor "array"
            for hdi in range(self.variable.parameters["n_hotdeck_array"]):
                this_var = f"donor_{vari}_{hdi}"
                array_vars.append(this_var)
                drop_list.append(this_var)

            #   Convert the donor values into a polars array datatype
            to_array.append(
                pl.concat_list(array_vars)
                .list.to_array(self.variable.parameters["n_hotdeck_array"])
                .alias(f"donor_{vari}")
            )

            #   The final list of array variables the donation comes from
            if vari in donate_vars:
                #   Actual variable to be donated
                drop_list_donor_arrays.append(f"donor_{vari}")
                rename_to = vari
            else:
                #   Index variable (i.e. donor's key) - keep as donor_{vari}
                rename_to = f"donor_{vari}"

            #   The polars expression to draw the nth value (___donor_index)
            #       For each donated var (and the index)
            select_donor.append(
                pl.col(f"donor_{vari}")
                .arr.get(pl.col("___donor_index"))
                .alias(rename_to)
            )

        #   Merge the files
        #       sort by model then random sort
        #       So that warmed are first (so there are enough obs to fill all
        #       the matched recipients)
        #   Then fill_null fills the potential donor values into the
        #       empty recipient rows
        #   Then keep only the recipients
        #   df_matched has a row for each matched recipient
        #       with n_hotdeck_array temp columns (filled) for each
        #       variable to be donated (and also for the donor index)
        df_matched = (
            pl.concat(
                df_donors_warm
                + df_donors_hd
                + [df_matched.with_columns(pl.lit(1).alias("___recipients"))],
                how="diagonal_relaxed",
            )
            .sort(sort_by)
            .with_columns(pl.col(fill_columns).fill_null(strategy="forward"))
            #   ___recipients is an int literal (pl.lit(1)), not
            #   boolean - filter() requires an actual Boolean
            #   expression, so this comparison isn't the redundant
            #   == True ruff's E712 originally suggested removing.
            .filter(pl.col("___recipients") == 1)
            .drop("___recipients")
        )

        #   Get selected column as ___donor_index
        #       and convert possible donors to array using expression
        #           in to_array
        #       then drop the individual variable in drop_list
        #       then select the donor using the donor_index from to_array
        #       then drop the no-longer-needed variables
        #   The final data set has a row for each recipient
        #       with the selected donated values for each variable
        #       in donate_vars and for the donor index
        df_matched = (
            df_matched.with_row_index(name="___donor_index")
            .with_columns(
                pl.col("___donor_index").mod(
                    self.variable.parameters["n_hotdeck_array"]
                )
            )
            .with_columns(to_array)
            .drop(drop_list)
            .with_columns(select_donor)
            .drop(["___donor_index", "___random_sort"])
            .drop(drop_list_donor_arrays)
        )

        df_matched = drop_if_exists(df_matched, self._NO_MATCH_KEY_COL)
        df_unmatched = drop_if_exists(df_unmatched, self._NO_MATCH_KEY_COL)

        return (nw_donors.from_polars(df_matched), nw_donors.from_polars(df_unmatched))

    def _hotdeck_donor_keys(
        self, df_donors: pl.DataFrame, model: list[str], random: np.ndarray
    ) -> pl.DataFrame:
        """
        Sort keys (___random_sort) for one copy of the hot deck donors
        (and StatMatch's donors - see _statmatch_merge). Recipients get
        uniform keys, and each takes the donor with the
        largest key below its own in its cell, so a donor's chance of being
        picked is the length of the interval its key starts.

        Weighted (self.weight - the Bayesian bootstrap's per-implicate
        weight when SRMI.Bootstrap is enabled, else the survey weight):
        the donors, in random order, split [0, 1) in proportion to their
        weights, so each is picked with probability equal to its share of
        the cell's weight. With the bootstrap, that's the Bayesian
        bootstrap hot deck (Rubin 1987; the approximate Bayesian bootstrap
        is its approximation): restricted to a cell and normalized, the
        bootstrap's draws are a Dirichlet(1, ..., 1) posterior draw of the
        cell's donor distribution, and every donor copy (every element of
        the n_hotdeck_array array) shares it - which is what makes the
        between-implicate variance proper. Donors with zero or missing
        weight are never picked.

        Unweighted: plain uniform keys, so the intervals are random
        spacings - each copy is its own Dirichlet draw.
        """
        df_donors = df_donors.with_columns(
            pl.Series("___random_sort", random, dtype=pl.Float64)
        )
        if self.weight == "" or self.weight not in df_donors.columns:
            return df_donors

        weight = pl.col(self.weight).cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0)
        return (
            df_donors.filter(weight > 0)
            .sort(model + ["___random_sort"])
            .with_columns(
                ((weight.cum_sum() - weight) / weight.sum())
                .over(model)
                .alias("___random_sort")
            )
        )

    def _statmatch_merge(
        self,
        df_donors: IntoFrameT,
        df_recipients: IntoFrameT,
        donate_vars: list[str],
        model: list[str],
    ) -> tuple[IntoFrameT, IntoFrameT]:
        """
        Do the actual stat match for this model: each recipient draws one
        donor from its cell, with replacement.

        Unweighted, uniformly: donors are numbered 1..n in the cell and a
        recipient's uniform draw u picks donor ceil(u * n).

        Weighted (self.weight - the Bayesian bootstrap's per-implicate
        weight when SRMI.Bootstrap is enabled, else the survey weight), in
        proportion to the weight - inverse-CDF sampling: the donors, in
        random order, split [0, 1) by their weight shares
        (_hotdeck_donor_keys), and a recipient's u picks the donor whose
        interval contains it - one sort of donors and recipients together
        and a forward fill, not a search per recipient. Donors with zero
        or missing weight are never picked.

        Parameters
        ----------
        df_donors : IntoFrameT
            Potential donor observations.
        df_recipients : IntoFrameT
            Potential recipient observations.
        donate_vars : list[str]
            List of variables to donate.
        model : list[str]
            List of variables to match on.

        Returns
        -------
        df_matched : IntoFrameT
            Matched recipients that found a donor (impute complete)
        df_unmatched : IntoFrameT
            Unmatched recipients with no donor (impute pending)

        """

        nw_donors = NarwhalsType(df_donors)
        nw_recipients = NarwhalsType(df_recipients)
        df_donors = nw_donors.to_polars().lazy().collect()
        df_recipients = nw_recipients.to_polars().lazy().collect()

        df_donors, df_recipients, model = self._substitute_empty_match_key(
            df_donors, df_recipients, model
        )

        rng = RandomNumberGenerator()

        self.logging.info(f"     Matching on: {model}")

        sort_donors = model.copy()
        sort_donors.extend(self.index)

        weighted = self.weight != "" and self.weight in df_donors.columns
        if weighted:
            #   Interval starts of each donor's weight share in its cell
            #       (zero-weight donors dropped)
            df_donors = self._hotdeck_donor_keys(
                df_donors=df_donors.sort(sort_donors),
                model=model,
                random=rng.uniform(size=safe_height(df_donors)),
            )
            sort_donors = model + ["___random_sort"]

        #   For each donor, assign them an index in their
        #       stat match cell
        #       i.e. if there are 8 donors with these characteristics
        #       They will have ___donornumber in { 1,2,3,4...,8}
        df_donors = (
            df_donors.sort(sort_donors)
            .with_columns(pl.lit(1).alias("___donornumber"))
            .with_columns(
                pl.cum_sum("___donornumber")
                .over(model)
                .cast(pl.Int64)
                .alias("___donornumber")
            )
        )

        #   By stat match cell, get a data set with the count
        #       of the number of donors
        #       For the chars above, there would be one row with
        #       ___nInGroup = 8
        countcol = model[len(model) - 1]
        df_donorsby = calculate_by(
            df=df_donors, column_stats={countcol: ["count"]}, by=model
        ).rename({f"{countcol}_n": "___nInGroup"})

        #   Merge the counts onto the recipient table
        [df_recipients, df_donorsby] = safe_upcast_list([df_recipients, df_donorsby])

        df_recipients = df_recipients.join(
            df_donorsby, on=model, how="left", nulls_equal=True, maintain_order="left"
        )

        #   Add a random number to recipients and then round (ceiling)
        #       to integer
        #   By matching this to df_donors on ___donornumber
        #       We will be randomly drawing a donor for each recipient
        u = rng.uniform(size=safe_height(df_recipients))
        if weighted:
            df_recipients = self._statmatch_weighted_donor_numbers(
                df_donors=df_donors, df_recipients=df_recipients, model=model, u=u
            )
        else:
            df_recipients = pl.concat(
                [
                    df_recipients,
                    pl.from_numpy(u, schema={"___donornumber": pl.Float64}),
                ],
                how="horizontal",
            ).with_columns(
                (pl.col("___donornumber") * pl.col("___nInGroup"))
                .ceil()
                .cast(pl.Int64)
                .alias("___donornumber")
            )

        #   Split the table into those recipients that found a match
        df_matched = df_recipients.filter(pl.col("___donornumber").is_not_null())

        #   and those that didn't
        #       These potential recipients will go through to the
        #       next model to try to find a donor
        df_unmatched = df_recipients.filter(pl.col("___donornumber").is_null()).drop(
            ["___donornumber", "___nInGroup"]
        )

        #   For those that have a match
        #       Merge recipients to donors to donate the values

        #   Match recipients to donors by the stat match variables (model)
        #       and the random donor index (___donornumber)
        JoinOn = model.copy()
        JoinOn.append("___donornumber")

        #   List of variables to keep on the donor file when matching
        #       Model variables
        donor_keep = JoinOn.copy()
        #       Donation variables
        donor_keep.extend(donate_vars)
        #       Index (to identify donors)
        donor_keep.extend(self.index)
        d_index_rename = {f"{vari}_right": f"donor_{vari}" for vari in self.index}

        #   Remove any duplicates, just in case - preserving order (see
        #   comment near the other list(set(...)) fixes in this file).
        donor_keep = list(dict.fromkeys(donor_keep))

        [df_matched, df_donors] = safe_upcast_list([df_matched, df_donors])
        df_matched = (
            df_matched.drop(donate_vars)
            .join(df_donors.select(donor_keep), on=JoinOn, how="left", nulls_equal=True, maintain_order="left")
            .rename(d_index_rename)
            .drop(["___donornumber", "___nInGroup"])
        )

        df_matched = drop_if_exists(df_matched, self._NO_MATCH_KEY_COL)
        df_unmatched = drop_if_exists(df_unmatched, self._NO_MATCH_KEY_COL)

        return (nw_donors.from_polars(df_matched), nw_donors.from_polars(df_unmatched))

    @staticmethod
    def _statmatch_weighted_donor_numbers(
        df_donors: pl.DataFrame,
        df_recipients: pl.DataFrame,
        model: list[str],
        u: np.ndarray,
    ) -> pl.DataFrame:
        """
        df_recipients with ___donornumber: the donor (in df_donors,
        numbered within its cell, with ___random_sort its weight
        interval's start) whose interval contains the recipient's u.
        Null where the recipient's cell has no donor.
        """
        df_recipients = df_recipients.with_row_index("___recipient_row")
        donors = df_donors.select(
            *model,
            "___random_sort",
            "___donornumber",
            pl.lit(None, dtype=pl.UInt32).alias("___recipient_row"),
        )
        recipients = df_recipients.select(
            *model,
            pl.Series("___random_sort", u, dtype=pl.Float64),
            pl.lit(None, dtype=pl.Int64).alias("___donornumber"),
            "___recipient_row",
        )
        df_numbers = (
            pl.concat(safe_upcast_list([donors, recipients]), how="vertical_relaxed")
            #   Donors before recipients at an equal key, so a u landing
            #       exactly on an interval start takes that interval
            .sort(model + ["___random_sort", "___recipient_row"], nulls_last=False)
            .with_columns(pl.col("___donornumber").forward_fill().over(model))
            .filter(pl.col("___recipient_row").is_not_null())
            .select("___recipient_row", "___donornumber")
        )
        return (
            df_recipients.join(df_numbers, on="___recipient_row", how="left", maintain_order="left")
            .sort("___recipient_row")
            .drop("___recipient_row")
        )

    ##########################################################
    ##########################################################
    #   HELPERS - Hot Deck/Stat Match - END
    ##########################################################
    ##########################################################

    ##########################################################
    ##########################################################
    #   HELPERS - pmm - START
    ##########################################################
    ##########################################################

    _PMM_WINSOR_TRUE_VALUE_COL = "___pmm_winsor_true_value___"

    def _pmm_winsorize_for_fit(self, df_model: IntoFrameT) -> tuple[IntoFrameT, bool]:
        """
        Clip the outcome before it's used to fit the regression that produces
        ___prediction, so a handful of extreme values don't distort the fit
        (matching Selection.lasso()'s same winsorize-before-fit pattern).

        Only the fit is affected - the donor's actual value must stay
        un-clipped, since it's what PMM copies onto the recipient. The true
        value is preserved in a temp column here and restored via
        _pmm_restore_true_value() once ___prediction has been computed from
        it, before df_model is used as the donor pool.

        Returns
        -------
        tuple[IntoFrameT, bool]
            The (possibly winsorized) df_model, and whether winsorizing
            actually happened (i.e. whether restoration is needed later).
        """
        #   [0, 1] is the no-winsorization sentinel (Parameters.pmm's default).
        winsor = self.variable.parameters.get("winsor", [0, 1])
        if list(winsor) == [0, 1]:
            return (df_model, False)
        #   (a y/n has no extreme values)
        if nw.from_native(df_model).lazy().collect_schema()[self.variable.impute_var] == nw.Boolean:
            return (df_model, False)

        df_model = (
            nw.from_native(df_model)
            .with_columns(
                nw.col(self.variable.impute_var).alias(self._PMM_WINSOR_TRUE_VALUE_COL)
            )
            .to_native()
        )
        df_model = winsorize_by_percentiles(
            df=df_model, percentiles=winsor, columns=self.variable.impute_var
        )
        return (df_model, True)

    def _pmm_restore_true_value(
        self, df_model: IntoFrameT, b_winsorized: bool
    ) -> IntoFrameT:
        if not b_winsorized:
            return df_model

        return (
            nw.from_native(df_model)
            .with_columns(
                nw.col(self._PMM_WINSOR_TRUE_VALUE_COL).alias(self.variable.impute_var)
            )
            .drop(self._PMM_WINSOR_TRUE_VALUE_COL)
            .to_native()
        )

    @staticmethod
    def _average_over_tied_rows(predictions: np.ndarray, df_mm) -> np.ndarray:
        """
        Average held-out donor predictions (out-of-bag or cv_folds) over
        donors with identical model-matrix rows.

        A held-out prediction still depends on the donor's own y, with
        the opposite sign to the in-sample fit: in a leaf of n donors
        sharing one x, a donor's out-of-bag prediction is about
        m - (y - m)/(n - 1), m the leaf mean. Recipients with that x all
        get m, and donors sharing it differ only by that term, so
        knearest matching would prefer donors whose y is near m and
        impute too narrow a distribution. Donors indistinguishable by x
        should be equally good matches: giving each their group's mean
        prediction (a function of x alone) does that, and the leak
        averages out (the mean of the leave-one-out means is m). Rows
        with distinct x are unchanged.
        """
        col = "___heldout_prediction___"
        nw_mm = nw.from_native(df_mm)
        cols_x = nw_mm.columns
        if not cols_x:
            return predictions
        return (
            nw_mm.with_columns(
                nw.new_series(col, predictions, nw.Float64, backend=nw_mm.implementation)
            )
            .select(nw.col(col).mean().over(*cols_x))[col]
            .to_numpy()
        )

    def _warn_sparse_group_levels(self, groups) -> None:
        for one_set in groups.all_sets:
            for level, has_data in zip(one_set.group_levels, one_set.has_data):
                n_with_data = int(has_data.sum())
                if n_with_data < 5:
                    self._warn(
                        f"     group_levels '{level}' has only {n_with_data} group(s) "
                        "with donors - its variance component is poorly determined"
                    )

    def _log_group_intercepts(
        self,
        groups,
        fit,
        sigma2_draw: np.ndarray,
        is_logit: bool,
        n_steps: int,
        step_label: str,
        k: float | None,
    ) -> None:
        scale = "logit scale, " if is_logit else ""
        fit_steps = "EM iterations" if len(groups.all_sets) == 1 else "Gibbs sweeps"
        self.logging.info(
            f"     group_levels random intercepts ({scale}{n_steps} {step_label}"
            + (
                ""
                if step_label != "backfitting step"
                else f", {fit.n_iter} {fit_steps}"
            )
            + (f", variances fixed by group_shrinkage_k={k}" if k is not None else "")
            + "):"
        )
        i = 0
        for one_set in groups.all_sets:
            for level_i in range(one_set.n_levels):
                level = describe(one_set.group_levels[: level_i + 1])
                self.logging.info(
                    f"         {level}: {int(one_set.has_data[level_i].sum())} groups "
                    f"with donors, {one_set.n_nodes[level_i]} in all, "
                    f"sd = {np.sqrt(fit.sigma2[i]):.4g} "
                    f"(drawn for this implicate: {np.sqrt(sigma2_draw[i]):.4g})"
                )
                i += 1
        if not is_logit:
            self.logging.info(f"         residual sd = {np.sqrt(fit.sigma2_e):.4g}")

    @staticmethod
    def _all_group_intercepts(fits) -> pl.DataFrame:
        """Each match_on entry's group effects in one table (the groups are in the same order in each)."""
        first, *others = (fit["df_group_intercepts"] for fit in fits)
        return first.with_columns(other.to_series(-1) for other in others)

    def _persist_group_intercepts(
        self, df: IntoFrameT, df_group_intercepts, group_levels: list
    ) -> IntoFrameT:
        kept = [c for c in safe_columns(df_group_intercepts) if c not in group_columns(group_levels)]
        #   Persist this iteration's freshly re-estimated group
        #       intercept back into the working df - "just another
        #       variable to keep and append", the same way
        #       donate_list values ride along, so next iteration's
        #       call to this same variable reads it back in instead of
        #       starting over from 0.
        #
        #   Joined on the GROUP columns, not the row index: the
        #       intercept depends only on a row's groups, and
        #       df_group_intercepts has exactly one row per group_levels
        #       combination, so this join can never add rows. (It used
        #       to be a per-row table stacked from df_model and
        #       df_impute - from iteration 2 on, with
        #       Where_predict_only_when_not_imputed=False, previously
        #       imputed recipients are in BOTH, so the stack listed them
        #       twice and the join duplicated them, compounding every
        #       iteration: 2,000 rows -> 4.6 million by iteration 4.)
        #
        #   A row in a group this fit never saw gets 0 - its prior
        #       mean. Values on rows outside this variable's sample are
        #       never read (only df_model's rows start from them).
        in_df = nw.from_native(df).lazy().collect_schema().names()
        df = nw.from_native(df).drop([c for c in kept if c in in_df]).to_native()
        df = (
            nw.from_native(
                join_list(
                    [df, df_group_intercepts],
                    on=group_columns(group_levels),
                    how="left",
                    #   (a missing group is a group too)
                    nulls_equal=True,
                )
            )
            .with_columns(nw.col(*kept).fill_null(0.0))
            .to_native()
        )
        return df

    def _fit_group_intercepts(
        self,
        df_model: pl.DataFrame,
        df_impute: pl.DataFrame,
        df_model_mm,
        model_factory,
        regmodel: Parameters.RegressionModel | None,
        group_levels: list,
        prior_intercept_col: str,
        predict: Callable[[dict], tuple[np.ndarray, np.ndarray]],
        joint: JointDraws | None = None,
    ) -> dict:
        """
        Fit the model jointly with nested random intercepts for
        group_levels (coarsest to finest, e.g. state -> county -> household),
        and draw the recipients' intercepts for imputation. With a list of
        lists, each one is its own set of nested intercepts, and they're
        added together (crossed_intercepts.py).

        Backfitting, as in mixed-effects random forests (Hajjem, Bellavance
        & Larocque 2014), alternating
          1. the fixed part - the model, fit with the row weight (the
             bootstrap's, or the survey weight) to y net of the current
             group intercepts u (for Logit: a weighted logit with u as an
             offset)
          2. the group intercepts, fit UNWEIGHTED to what the fixed part
             leaves: the random-intercept model by maximum likelihood (EM),
             or for Logit the logistic GLMM by Polya-Gamma Gibbs with the
             fixed part as an offset (crossed_intercepts.logit_gibbs;
             needs the optional polyagamma package).
        OLS backfits to convergence within the call (the fits are cheap);
        Logit alternates twice in the first SRMI iteration and once after;
        any other estimator once per call. The SRMI iterations continue it,
        each starting from the intercepts persisted by the last.

        For an estimator, what the fixed part leaves is from predictions by
        models that didn't see each donor (cv_folds or out-of-bag), if there
        are any: a flexible model can fit its own donors so closely that
        nothing is left for the groups.

        Why unweighted: a weight inside a group counts a row as several
        identical members of it, overstating how alike the group's members
        are (badly so for small groups such as households). The survey
        weight is a predictor instead, as in mice (SRMI.AddVariable). So
        the bootstrap supplies the fixed part's uncertainty, and the group
        effects' is drawn: donors use the posterior mean intercepts,
        recipients a posterior draw of the intercepts together with the
        level variances.

        Parameters.Regression()'s group_shrinkage_k, if set, holds every
        level's variance at sigma2_e / k instead of estimating it.

        predict: the donors' and recipients' predictions from a fit's model,
        as they're matched on (an estimator's only).

        joint: the random numbers for the recipients' draws, with several
        match_on entries.

        Returns a dict: model (the final fixed-part fit), fit_factory /
        y_for_fit / fit_sample_weight (what it was fit with - cv_folds
        refits the same way), u_model (donor rows' posterior mean total
        intercept), u_impute (recipient rows' drawn total intercept),
        df_group_intercepts (posterior means, one row per group
        combination, column prior_intercept_col), sigma2 (each level's
        estimated variance).
        """

        impute_var = self.variable.impute_var
        is_logit = regmodel == Parameters.RegressionModel.Logit
        k = self.variable.parameters.get("group_shrinkage_k", None)

        groups = encode_groups(df_model, df_impute, group_levels)
        rng = RandomNumberGenerator()
        y = df_model[impute_var].cast(pl.Float64).to_numpy()
        n_rows = len(y)
        if self.weight != "":
            w_original = df_model[self.weight].cast(pl.Float64).to_numpy()
        else:
            w_original = np.ones(n_rows)
        #   The group effects are fit unweighted, as in mice (the survey
        #       weight is a predictor instead - see SRMI.AddVariable): a
        #       row weight inside a group counts the row as several
        #       identical members of it, which overstates how alike a
        #       group's members are (badly so for small groups such as
        #       households). Their uncertainty comes from drawing them, and
        #       the variances, from the posterior - not from the bootstrap.
        #       A tree model's own fit (its fixed part) keeps the weight.
        w = np.ones(n_rows)

        if prior_intercept_col in df_model.columns:
            u = df_model[prior_intercept_col].fill_null(0.0).cast(pl.Float64).to_numpy()
        else:
            u = np.zeros(n_rows)

        self._warn_sparse_group_levels(groups)

        fit = None
        estimated = {}
        fit_sample_weight = w_original if self.weight != "" else None
        has_prior = prior_intercept_col in df_model.columns
        linear = (
            not is_logit
            and regmodel == Parameters.RegressionModel.OLS
            and self.variable.parameters.get("estimator") is None
        )
        if is_logit or linear:
            from sklearn.linear_model import LinearRegression

            X = np.column_stack([np.ones(n_rows), df_model_mm.to_numpy().astype(float)])
        if is_logit:
            #   The fixed part a weighted logit, the group intercepts an
            #       unweighted logistic GLMM (Polya-Gamma Gibbs) with it as
            #       the offset, the fixed part refit over posterior draws of
            #       the intercepts (Monte Carlo EM). Starts from the last
            #       SRMI iteration's intercepts, if any.
            fit_factory = LinearRegression
            beta, draws = logit_offset_group_effects(
                groups,
                X,
                y,
                w_original,
                rng=rng,
                u_start=u if has_prior else None,
                variance_ratio_k=k,
                gibbs=logit_gibbs,
            )
            fit = draws.fit
            u = float(draws.beta[0]) + fit.total_model(groups)
            n_steps, step_label = fit.n_iter, "Gibbs sweeps"
            target = X @ beta
            #   The chain's free constant goes with the intercepts: the
            #       recipients' draw keeps its own
            u_model = u
            u_impute = float(draws.beta_draw[0]) + groups.total_impute(draws.v_draw)
            sigma2_draw = draws.sigma2_draw
        elif linear:
            #   Backfitting: weighted least squares for the fixed part, net
            #       of the group intercepts; unweighted ML (EM) for the
            #       intercepts, on its residual - to convergence (each step
            #       is cheap). The intercepts are centered each step, so the
            #       constant doesn't drift slowly between beta and them.
            fit_factory = model_factory
            if len(groups.all_sets) > 1:
                beta, fit, n_steps = fit_linear(groups, X, y, w_original, rng, variance_ratio_k=k)
            else:
                beta = None
                for n_steps in range(1, 201):
                    beta_new = np.linalg.lstsq(
                        X * np.sqrt(w_original)[:, None],
                        (y - u) * np.sqrt(w_original),
                        rcond=None,
                    )[0]
                    fit = fit_intercepts(groups, y - X @ beta_new, w, rng, variance_ratio_k=k, init=fit)
                    u = fit.total_model(groups)
                    u = u - u.mean()
                    done = beta is not None and np.max(np.abs(beta_new - beta)) < 1e-7 * (
                        1 + np.max(np.abs(beta))
                    )
                    beta = beta_new
                    if done:
                        break
                fit = fit_intercepts(groups, y - X @ beta, w, rng, variance_ratio_k=k, init=fit)
            step_label = "backfitting steps"
            target = X @ beta
            u_model = fit.total_model(groups)
            rng_draw = rng if joint is None else joint.rng(y - target)
            v_draw, sigma2_draw = draw_intercepts(groups, y - target, w, fit, rng_draw, variance_ratio_k=k)
            u_impute = groups.total_impute(v_draw)
        else:
            #   Any other estimator: one backfitting step per call - fit it
            #       (weighted) to y net of the intercepts persisted by the
            #       last SRMI iteration, then the intercepts (unweighted) to
            #       its residual. The SRMI iterations continue the
            #       backfitting.
            fit_factory = model_factory
            model = fit_factory()
            model.fit(
                X=df_model_mm,
                y=pl.Series(impute_var, y - u),
                **(
                    {}
                    if fit_sample_weight is None
                    else {"sample_weight": fit_sample_weight}
                ),
            )
            y_fit = y - u
            estimator_fit = dict(
                model=model,
                fit_factory=fit_factory,
                y_for_fit=pl.Series(impute_var, y_fit),
                fit_sample_weight=fit_sample_weight,
            )
            fixed_part = predict(estimator_fit)
            f = fixed_part[0]
            fit = fit_intercepts(groups, y - f, w, rng, variance_ratio_k=k)
            n_steps, step_label = 1, "backfitting step"
            u_model = fit.total_model(groups)
            rng_draw = rng if joint is None else joint.rng(y - f)
            v_draw, sigma2_draw = draw_intercepts(groups, y - f, w, fit, rng_draw, variance_ratio_k=k)
            u_impute = groups.total_impute(v_draw)
            estimated = dict(fixed_part=fixed_part, cross_fit=estimator_fit["cross_fit"])

        if is_logit or linear:
            #   The fixed part as an ordinary sklearn model, for prediction,
            #       df_betas and cv_folds: fit to its own linear predictor
            #       (reproducing beta exactly)
            model = LinearRegression()
            model.fit(X=df_model_mm, y=pl.Series(impute_var, target))
            fit_factory = LinearRegression
            y_fit = target
            fit_sample_weight = None

        if not fit.converged and step_label != "Gibbs sweeps":
            self._warn(
                f"     group_levels: the variance components didn't converge in "
                f"{fit.n_iter} iterations"
            )

        self._log_group_intercepts(
            groups, fit, sigma2_draw, is_logit, n_steps, step_label, k
        )

        return dict(
            model=model,
            fit_factory=fit_factory,
            y_for_fit=pl.Series(impute_var, y_fit),
            fit_sample_weight=fit_sample_weight,
            u_model=u_model,
            u_impute=u_impute,
            sigma2=fit.sigma2.copy(),
            df_group_intercepts=groups.by_group(fit, prior_intercept_col),
            **estimated,
        )

    ##########################################################
    ##########################################################
    #   HELPERS - pmm - END
    ##########################################################
    ##########################################################
    ##########################################################
    ##########################################################
    #   HELPERS - General - START
    ##########################################################
    ##########################################################

    def _draw_interpolated_percentiles(
        self, df: IntoFrameT, percentiles: list
    ) -> tuple[IntoFrameT, IntoFrameT]:
        tail = "gaussian"

        draw = DrawFromQuantileVectors(
            df_quantiles=df, alphas=percentiles, tails=tail, seed=generate_seed()
        )
        df_results = draw.draw_random_values()

        return (
            (nw.from_native(df_results).select("p").to_native()),
            (nw.from_native(df_results).select("values").to_native()),
        )

    def _find_nearest_neighbor_by(
        self,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        knearest: int,
        match_on: list[str],
        donate_vars: list[str],
        donate_by: list[str] | None = None,
    ) -> IntoFrameT:
        return self._find_nearest_neighbor(
            df_model=df_model,
            df_impute=df_impute,
            knearest=knearest,
            match_on=match_on,
            donate_vars=donate_vars,
            donate_by=donate_by,
        )

    def _find_nearest_neighbor(
        self,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        knearest: int,
        match_on: list[str],
        donate_vars: list[str],
        donate_by: list[str] | None = None,
    ) -> IntoFrameT:
        """
        Predictive mean matching: each recipient (df_impute row) gets
        donate_vars from a donor (df_model row) drawn at random from the
        knearest donors closest on match_on - within its donate_by group, if
        set. All groups are matched in one pass (see
        utilities/pmm_matching.py).

        A group with fewer donors than knearest matches among all of them
        (logged). A group with recipients but no donors is an error: the
        donate_by restriction can't be met there, and relaxing it or leaving
        the recipients unimputed would hide that.

        Returns df_impute's index (plus donate_by, and the Variable's
        weight if present) with the donated donate_vars, in df_impute's row
        order.
        """
        donate_by = list(donate_by) if donate_by else []
        self.logging.info(
            f"     Finding {knearest} nearest neighbors on {match_on}"
            + (f", within donate_by={donate_by} groups" if donate_by else "")
        )

        nw_model = NarwhalsType(df_model)
        df_model = nw_model.to_polars().lazy().collect()
        df_impute = NarwhalsType(df_impute).to_polars().lazy().collect()

        donor_values, recipient_values = (
            df.select(pl.col(match_on).cast(pl.Float64)).to_numpy() for df in (df_model, df_impute)
        )

        #   Exact ties are broken at random per recipient inside
        #       match_nearest - no jitter here (see its docstring)
        rng = RandomNumberGenerator()

        if donate_by:
            donor_groups, recipient_groups, df_group_keys = group_codes(
                df_model.select(donate_by), df_impute.select(donate_by)
            )
            n_groups = df_group_keys.height
            n_donors = np.bincount(donor_groups, minlength=n_groups)
            n_recipients = np.bincount(recipient_groups, minlength=n_groups)

            no_donors = (n_recipients > 0) & (n_donors == 0)
            if no_donors.any():
                df_empty = df_group_keys.with_columns(
                    pl.Series("recipients", n_recipients)
                ).filter(pl.Series(no_donors))
                message = (
                    f"pmm for {self.variable.impute_var}: {df_empty.height} "
                    f"donate_by={donate_by} group(s) have recipients but no "
                    f"donors, so they can't be matched within their group:\n"
                    f"{df_empty.head(20)}\n"
                    "Coarsen donate_by, or check why those groups have no "
                    "observed values (Where/Where_predict)."
                )
                self.logging.error(message)
                raise ValueError(message)

            capped = (n_recipients > 0) & (n_donors < knearest)
            if capped.any():
                df_capped = df_group_keys.with_columns(
                    pl.Series("donors", n_donors), pl.Series("recipients", n_recipients)
                ).filter(pl.Series(capped))
                self._warn(
                    f"     {df_capped.height} donate_by group(s) have fewer than "
                    f"knearest={knearest} donors - matching among all of their "
                    f"donors:\n{df_capped.sort('donors').head(10)}"
                )
        else:
            donor_groups = recipient_groups = None
            if len(donor_values) == 0 and len(recipient_values) > 0:
                message = (
                    f"pmm for {self.variable.impute_var}: no donors to match "
                    f"{len(recipient_values)} recipient(s) to"
                )
                self.logging.error(message)
                raise ValueError(message)
            if 0 < len(donor_values) < knearest:
                self._warn(
                    f"     Only {len(donor_values)} donors, fewer than "
                    f"knearest={knearest} - matching among all of them"
                )

        self.logging.info(f"     Randomly picking one and donating {donate_vars}")
        how = dict(knearest=knearest, rng=rng, donor_groups=donor_groups, recipient_groups=recipient_groups)
        if len(match_on) == 1:
            donor_index, _ = match_nearest(donor_values[:, 0], recipient_values[:, 0], **how)
        else:
            donor_index = match_nearest_k(donor_values, recipient_values, workers=Config().cpus, **how)

        df_matched = df_model.select(donate_vars + self.index)[donor_index]

        #   Most common matches
        self.logging.info("     Most common matches: ")
        df_matchcount = (
            nw.from_native(
                calculate_by(
                    df=df_matched.with_columns(pl.lit(1).alias("nDonors")),
                    column_stats={"nDonors": ["count"]},
                    by=self.index,
                    no_suffix=True,
                )
            )
            .sort(["nDonors"], descending=True)
            .to_native()
        )
        self.logging.info(df_matchcount.head(5).lazy().collect())
        self.logging.info("\n\n")

        #   donate_by rides along so downstream rank-alignment can stay
        #       within-group.
        keep_vars = self.index + [vari for vari in donate_by if vari not in self.index]
        #   self.original_variable.weight (the SRMI's survey
        #       weight - _post_impute_statistics reads it, not self.weight,
        #       for its descriptive display) needs to survive this narrowing
        #       too - only if the caller already fetched it.
        if (
            self.original_variable.weight != ""
            and self.original_variable.weight not in keep_vars
            and self.original_variable.weight in df_impute.columns
        ):
            keep_vars.append(self.original_variable.weight)
        df_matched = pl.concat(
            [df_impute.select(keep_vars), df_matched.select(donate_vars)],
            how="horizontal",
        )

        return nw_model.from_polars(df_matched)

    ##########################################################
    #   HELPERS - Within-unit rounds (see groups.py)
    ##########################################################
    _ROUNDS_MODELTYPES = (
        Variable.ModelType.Regression,
        Variable.ModelType.RandomForest,
        Variable.ModelType.XGBoost,
        Variable.ModelType.CatBoost,
        Variable.ModelType.SklearnModel,
        Variable.ModelType.LightGBM,
        Variable.ModelType.Multinomial,
        Variable.ModelType.OrderedCategorical,
    )

    def _rounds_group(self, df: IntoFrameT) -> str | None:
        """
        The group to draw this variable's recipients over member by member,
        or None to draw them all at once. Automatic (within_unit=None): when
        the variable's own group features are in its model; within_unit=False
        turns it off, a group name forces that group.
        """
        groups = getattr(self.parent, "groups", None) or {}
        within = getattr(self.variable, "within_unit", None)
        if not groups or within is False:
            return None
        if within is None and self.variable.modeltype in (Variable.ModelType.HotDeck, Variable.ModelType.StatMatch):
            #   These only use their cells
            cells = {c for model in self.variable.parameters["model_list"] for c in model}
            if not cells & set(unit_groups.features_of(groups, self.variable.impute_var)):
                return None
        if isinstance(within, str):
            name = within
        else:
            if not unit_groups.features_of(groups, self.variable.impute_var):
                return None
            model_vars = self.variable.process_model(df)[2]
            names = unit_groups.own_features(groups, self.variable.impute_var, model_vars)
            if not names:
                return None
            name = unit_groups.rounds_group(groups, df, names)

        if (
            self.variable.modelfunction is not None
            or not (
                self.variable.modeltype in self._ROUNDS_MODELTYPES
                or isinstance(self.variable.modeltype, own_model.Imputer)
            )
        ):
            raise NotImplementedError(
                f"{self.variable.impute_var}: within-unit rounds aren't available for "
                f"{self.variable.modeltype} - pass Variable(within_unit=False)"
            )
        return name

    def _draw_rounds(
        self,
        df: IntoFrameT,
        df_impute: IntoFrameT,
        draw,
        predict,
        merge_list: list | str,
        keep_vars: list | None = None,
    ) -> tuple[IntoFrameT, IntoFrameT]:
        """
        Draw the recipients and merge them into df. Returns (df, every
        drawn recipient row).

        draw(rows) -> rows with the imputed values; df_impute already has the
        method's predictions. With within-unit rounds, round r takes each
        unit's r-th recipient in row order: between rounds this variable's
        group features are refreshed, and the next round's rows are re-read
        from the updated data and given predictions by predict(rows), from
        the model already fit - it isn't refit.
        """
        name = getattr(self, "rounds_group", None)
        if name is None:
            df_drawn = draw(df_impute)
            df = self._merge_imputes_to_df(df_imputed=df_drawn, df=df, merge_list=merge_list)
            return df, df_drawn

        groups = self.parent.groups
        unit = groups[name].index_columns(name)
        ids = NarwhalsType(df_impute).to_polars().lazy().select(self.index)
        rounds = (
            NarwhalsType(df)
            .to_polars()
            .lazy()
            .select(list(dict.fromkeys(self.index + unit)))
            .join(ids, on=self.index, how="semi")
            .sort("___rownumber")
            .with_columns((pl.int_range(pl.len()).over(unit) + 1).alias("___round___"))
            .select(self.index + ["___round___"])
            .collect()
        )
        n_rounds = rounds["___round___"].max()
        self.logging.info(
            f"     Within-unit rounds over {name!r}: {n_rounds} "
            f"({rounds['___round___'].value_counts().sort('___round___')['count'].to_list()} recipients)"
        )

        def _in_round(rows, r):
            keys = nw.from_native(rounds.filter(pl.col("___round___") == r).drop("___round___"))
            return nw.from_native(rows).join(keys, on=self.index, how="semi").to_native()

        drawn = []
        for r in range(1, n_rounds + 1):
            if r == 1:
                rows = _in_round(df_impute, r)
            else:
                if getattr(self.variable.transforms, "post_between_draws", False):
                    for transform in self.variable.transforms.post:
                        df = transform.call(df)
                df = unit_groups.with_features(
                    df,
                    groups,
                    variables=unit_groups.changed_by(self.variable),
                    without_me=True,
                )
                rows = predict(_in_round(self.df_impute(df=df, keep_vars=keep_vars), r))
            df_drawn = draw(rows)
            df = self._merge_imputes_to_df(df_imputed=df_drawn, df=df, merge_list=merge_list)
            drawn.append(df_drawn)
        return df, concat_wrapper(drawn, how="diagonal")

    def _merge_imputes_to_df(
        self, df_imputed: IntoFrameT, df: IntoFrameT, merge_list: list | str
    ) -> IntoFrameT:
        if type(merge_list) is str:
            merge_list = [merge_list]
        #   Merge results onto main file
        replace_list = []
        #   A y/n's follow-ups (see SRMI._donate_follow_ups): only where they're
        #       imputed, and not for someone whose y/n hasn't changed
        follow_ups = getattr(self.variable, "follow_ups", {})
        #   ... and the major group of an occupation, just where the occupation is
        donated_groups = getattr(self.variable, "donated_groups", {})
        replaced = {}
        yn = self.variable.impute_var
        for vari in merge_list:
            replace = ~nw.col(f"{vari}_right").is_null()
            if vari in donated_groups:
                replace = replaced[donated_groups[vari]]
            elif vari in follow_ups:
                same = (nw.col(yn) == nw.col(f"{yn}_right")).fill_null(False)
                replace = replace & nw.col(follow_ups[vari]) & ~same
            replaced[vari] = replace
            replace_list.append(
                nw.when(replace)
                .then(nw.col(f"{vari}_right"))
                .otherwise(nw.col(vari))
                .alias(vari)
            )

        imputed_keep = self.index.copy()
        imputed_keep.extend(merge_list)

        df = (
            nw.from_native(
                join_list(
                    [df, (nw.from_native(df_imputed).select(imputed_keep).to_native())],
                    on=self.index,
                    how="left",
                )
            )
            .with_columns(replace_list)
            .drop([f"{vari}_right" for vari in merge_list])
            .to_native()
        )

        df = compress_df(df=df, cols=merge_list)

        return df

    def _post_impute_statistics_items(self=None) -> list[str]:
        return [
            "n",
            "n|notmissing",
            "mean",
            #   Plain (not |not0) - unlike the |not0 variants below, this
            #       is safe to use as-is for a variable where 0 is a
            #       genuine value (e.g. Variable.two_part()'s semicontinuous
            #       output) - SRMI.convergence() relies on this one, not
            #       std|not0, for chainVar (see convergence.py).
            "std",
            "mean|not0",
            "std|not0",
            "q10|not0",
            "q25|not0",
            "q50|not0",
            "q75|not0",
            "q90|not0",
            "min|not0",
            "max|not0",
        ]

    def _post_impute_statistics(
        self,
        df_model: IntoFrameT,
        df_impute: IntoFrameT,
        donate_vars: list = None,
        append: bool = True,
        show_by: bool = True,
    ):
        #   SRMI.convergence()'s chainMean/chainVar equivalent - the
        #       mean/std of JUST this variable's own newly-imputed
        #       values this call (unweighted, matching mice's own
        #       chainMean/chainVar, which are also unweighted).
        #       Independent of donate_vars (which may carry unrelated
        #       donate_list extras) and independent of the descriptive-
        #       stats table built below (which is display-oriented -
        #       "Variable" is blanked past each call's first row for
        #       print-friendliness, so a caller can't reliably re-
        #       identify which row is impute_var's own afterward when
        #       there's more than one donate_var). None for a non-
        #       numeric/boolean target (e.g. Multinomial()/
        #       OrderedCategorical()'s category labels, or a string-
        #       valued HotDeck/StatMatch donate) - no meaningful
        #       mean/std there, and no convergence tracking for it.
        self.chain_mean = None
        self.chain_std = None
        #   (a category's codes are numbers without a meaningful mean)
        codes = [c for c, order in getattr(self.variable, "categories", {}).items() if order is None]
        numeric_impute_cols = (
            nw.from_native(df_impute)
            .lazy()
            .select(cs.numeric(), cs.boolean())
            .collect_schema()
            .names()
        )
        if self.variable.impute_var in numeric_impute_cols and self.variable.impute_var not in codes:
            imputed_values = (
                nw.from_native(df_impute)
                .lazy()
                .select(nw.col(self.variable.impute_var).cast(nw.Float64))
                .collect()[self.variable.impute_var]
                .to_numpy()
            )
            if imputed_values.size > 0:
                self.chain_mean = float(np.nanmean(imputed_values))
                self.chain_std = (
                    float(np.nanstd(imputed_values, ddof=1))
                    if imputed_values.size > 1
                    else float("nan")
                )

        if donate_vars is None:
            donate_vars = [self.variable.impute_var]

        #   Weighted by the SRMI's survey weight (not the bootstrap's) - every
        #       method uses the weight. A copy of donate_vars: callers reuse
        #       theirs as the merge list.
        weight = self.original_variable.weight
        keep_list = list(donate_vars)
        if weight != "" and weight not in keep_list:
            keep_list.append(weight)

        df_summary = concat_wrapper(
            [
                (
                    nw.from_native(df_model)
                    .select(keep_list)
                    .with_columns(nw.lit(0).alias("Imputed"))
                    .to_native()
                ),
                (
                    nw.from_native(df_impute)
                    .select(keep_list)
                    .with_columns(nw.lit(1).alias("Imputed"))
                    .to_native()
                ),
            ],
            how="diagonal",
        )

        self.logging.info(f"Post-imputation statistics for {donate_vars}")
        self.logging.info(f"    Where:          {self.variable.sample.Where}")
        self.logging.info(f"    Where (impute): {self.variable.sample.Where_impute}")

        #   Non-numeric donate_vars (category labels from Multinomial()/
        #       OrderedCategorical(), string HotDeck/StatMatch donates) get a
        #       tabulate-style donors-vs-imputed table instead - the numeric
        #       table below can't summarize them. Done before the
        #       has_summarizable_dtype early return, which is exactly the
        #       all-categorical case.
        summarizable_cols = (
            nw.from_native(df_summary)
            .lazy()
            .select(cs.numeric(), cs.boolean())
            .collect_schema()
            .names()
        )
        category_vars = [c for c in donate_vars if c not in summarizable_cols or c in codes]
        if category_vars:
            self._post_impute_category_stats(
                df_summary=df_summary,
                category_vars=category_vars,
                weight=weight,
                append=append,
                show_by=show_by,
            )
            if len(category_vars) == len(donate_vars):
                self.logging.info(f"    (descriptive stats skipped - {donate_vars} are categories)")
                return
            donate_vars = [c for c in donate_vars if c not in codes]

        #   Statistics' default stat list (mean/std/quantiles) is numeric/
        #       boolean only - it silently drops any other-dtype column
        #       from consideration (Statistics._resolve_summary_df's
        #       cs.numeric()/cs.boolean() select), which is fine when
        #       donate_vars is a mix (the non-numeric ones just don't
        #       appear in the table) but crashes downstream if EVERY
        #       donate_vars column ends up dropped - e.g. a category
        #       label (Multinomial(), OrderedCategorical(), or a
        #       string-valued HotDeck/StatMatch donate_vars). Skip the
        #       stats computation entirely in that case rather than let
        #       it crash - there's nothing numeric to summarize.
        #       IMPORTANT: check donate_vars specifically, not all of
        #       df_summary - df_summary always ALSO carries the numeric
        #       "Imputed" grouping flag (set just above), so checking
        #       df_summary broadly is always true and never actually
        #       catches this case; when it doesn't, column_stats ends up
        #       {} for every real column and calculate_by()/
        #       _batched_quantiles() is left grouping by "Imputed" with
        #       nothing to aggregate, which raises narwhals'
        #       "group_by keys contained duplicate output name 'Imputed'"
        #       instead of the intended clean skip.
        has_summarizable_dtype = (
            len(
                nw.from_native(df_summary)
                .lazy()
                .select(donate_vars)
                .select(cs.numeric(), cs.boolean())
                .collect_schema()
                .names()
            )
            > 0
        )
        if not has_summarizable_dtype:
            self.logging.info(
                f"    (descriptive stats skipped - {donate_vars} has no "
                f"numeric/boolean column to summarize)"
            )
            return

        if self.parent.imputation_stats is not None:
            stats_to_calculate = self.parent.imputation_stats
        else:
            stats_to_calculate = Impute._post_impute_statistics_items()
        statistics = Statistics(stats=stats_to_calculate, columns=donate_vars)
        summarize_by = {"All": [], "impute": ["Imputed"]}

        stats_post = StatCalculator(
            df=df_summary,
            statistics=statistics,
            weight=weight,
            by=summarize_by,
            display=False,
            round_output=False,
        )
        stats_post.rounding.cols_exclude = stats_post.rounding.cols_n
        if self.verbose:
            stats_post.print(round_output=True, sub_log=self.logging)

        if append and stats_post.df_estimates is not None:
            cols_stats = (
                nw.from_native(stats_post.df_estimates).lazy().collect_schema().names()
            )
            df_empty = (
                nw.from_native(stats_post.df_estimates)
                .head(0)
                .with_columns([nw.lit(None).alias(coli) for coli in cols_stats])
                .to_native()
            )

            df_post_impute = stats_post.df_estimates
            if len(self.variable.By) and show_by:
                df_post_impute = (
                    nw.from_native(df_post_impute)
                    .with_columns(nw.lit(str(self.current_by)).alias("By"))
                    .to_native()
                )

            df_post_impute = concat_wrapper([df_post_impute, df_empty], how="diagonal")

            if self.df_post_impute_statistics is None:
                self.df_post_impute_statistics = df_post_impute
            else:
                self.df_post_impute_statistics = concat_wrapper(
                    [self.df_post_impute_statistics, df_post_impute], how="diagonal"
                )

    def _post_impute_category_stats(
        self,
        df_summary: IntoFrameT,
        category_vars: list[str],
        weight: str = "",
        append: bool = True,
        show_by: bool = True,
    ):
        """
        Donors-vs-imputed tabulation for non-numeric imputed/donated
        columns (see utilities/category_stats.py) - logged per variable
        here (with verbose), and accumulated on self.df_category_stats for
        Implicate's per-iteration and end-of-run summaries.
        """
        df_long = category_stats_long(
            df_summary=df_summary,
            variables=category_vars,
            weight=weight,
        )
        if len(self.variable.By) and show_by:
            df_long = df_long.with_columns(pl.lit(str(self.current_by)).alias("By"))
        #   HotDeck/StatMatch call this once per matching pass, each time
        #       against the same full donor pool - "pass" lets
        #       pool_category_stats count donors once rather than per pass.
        self._category_stats_pass += 1
        df_long = df_long.with_columns(pl.lit(self._category_stats_pass).alias("pass"))

        for vari in category_vars if self.verbose else []:
            self.logging.info(f"Post-imputation tabulation for {vari}")
            print_longer_table(
                category_stats_wide(df_long.filter(pl.col("Variable") == vari)),
                logging=self.logging,
            )

        if append:
            if self.df_category_stats is None:
                self.df_category_stats = df_long
            else:
                self.df_category_stats = pl.concat(
                    [self.df_category_stats, df_long], how="diagonal"
                )

    def df_impute(self, df: IntoFrameT, keep_vars: list | None = None) -> IntoFrameT:
        if keep_vars is None:
            keep_vars = safe_columns(df)

        return self.variable.with_categories(
            nw.from_native(self.variable.df_impute_where(df=df, keep_vars=keep_vars))
            .select(keep_vars)
            .lazy()
            .collect()
            .to_native()
        )

    def df_model(
        self, df: IntoFrameT, keep_vars: list | None = None, drop_imputed: bool = False
    ) -> IntoFrameT:
        if keep_vars is None:
            keep_vars = nw.from_native(df).lazy().collect_schema().names()

        #   df_predict_where's result gets filtered on impute_var nullness
        #       right below - make sure impute_var survives the keep_vars
        #       projection inside df_predict_where even if the caller didn't
        #       ask for it, then narrow back to keep_vars via the .select()
        #       below.
        where_keep_vars = keep_vars
        if self.variable.impute_var not in keep_vars:
            where_keep_vars = keep_vars + [self.variable.impute_var]

        df = (
            nw.from_native(
                self.variable.df_predict_where(
                    df=df, drop_imputed=drop_imputed, keep_vars=where_keep_vars
                )
            )
            .filter(~nw.col(self.variable.impute_var).is_null())
            .select(keep_vars)
            .lazy()
            .collect()
            .to_native()
        )

        return self.variable.with_categories(df)

    ##########################################################
    ##########################################################
    #   HELPERS - General - END
    ##########################################################
    ##########################################################


def _at_least(ranks: pl.Series) -> np.ndarray:
    """One 0/1 column for each category that's observed but the lowest: is it that one or higher?"""
    ranks = ranks.to_numpy()
    observed = np.unique(ranks)
    y = (ranks[:, None] >= observed[1:]).astype(np.int8)
    #   (scikit-learn wants one y as a vector, and there's always at least one)
    return y if y.shape[1] > 1 else y.sum(axis=1)


def _values_to_avoid(donors: pl.Series, avoid: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """The donors' categories, and the one each recipient can't be given, as numbers. -1: no donor has it."""
    dtype = donors.dtype if donors.dtype.is_numeric() else pl.String
    donors, avoid = donors.cast(dtype), avoid.cast(dtype)
    values = donors.unique()
    codes = pl.arange(0, len(values), eager=True)
    return (
        donors.replace_strict(values, codes, return_dtype=pl.Int64).to_numpy(),
        avoid.replace_strict(values, codes, default=-1, return_dtype=pl.Int64).fill_null(-1).to_numpy(),
    )


def _matrix_32_bit(df: pl.DataFrame, columns_at_a_time: int = 64) -> np.ndarray:
    """
    df's columns as scikit-learn's trees use them, so that it doesn't copy them.

    One predictor with decimals makes all of .to_numpy() 64-bit: with the 0/1
    columns of a few long lists of categories, twice as much as this, and then
    scikit-learn's own copy of it.
    """
    matrix = np.empty(df.shape, dtype=np.float32)
    for start in range(0, df.width, columns_at_a_time):
        block = df[:, start : start + columns_at_a_time]
        matrix[:, start : start + block.width] = block.select(pl.all().cast(pl.Float32)).to_numpy()
    return matrix


#   Each tree has a count of every category at every node: 140 MB for 50,000
#       people and 500 categories
_TREES_IN_MEMORY = 500 * 2**20


def _trees_at_once(cpus: int, tree_bytes: float) -> int:
    """As many trees as there are CPUs, or as fit in _TREES_IN_MEMORY. The trees are the same either way."""
    return max(1, min(cpus, int(_TREES_IN_MEMORY // max(tree_bytes, 1))))


def _most_tree_bytes(y: np.ndarray, settings: dict) -> float:
    """The most a tree can take, before there's one to measure: a leaf for each person that it's fit to."""
    limit, n = settings.get("max_samples"), len(y)
    if settings.get("bootstrap") and limit is not None:
        n = min(n, int(n * limit) if isinstance(limit, float) else int(limit))
    counts = 2 * y.shape[1] if y.ndim > 1 else len(np.unique(y))
    #   (a bootstrap sample has 63% of the people, and there are up to 2 nodes for each leaf)
    return 2 * n * (0.64 if settings.get("bootstrap") else 1) * counts * 8


def _probabilities(forest, X: np.ndarray, rows_at_a_time: int = 5_000) -> np.ndarray:
    """
    predict_proba() with a column for each category, or for each of _at_least()'s y/n's.

    Some rows at a time, because each of scikit-learn's threads has every
    category's probability for all of the rows that it's given.
    """
    found = []
    for start in range(0, len(X), rows_at_a_time):
        p = forest.predict_proba(X[start : start + rows_at_a_time])
        p = np.stack([yn[:, -1] for yn in p], axis=1) if isinstance(p, list) else p
        found.append(p.astype(np.float32))
    return np.concatenate(found)
