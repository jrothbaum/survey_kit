from __future__ import annotations

import polars as pl
import narwhals as nw
from narwhals.typing import IntoFrameT
from enum import Enum
from copy import deepcopy

from ..utilities.formula_builder import FormulaBuilder
from ..utilities.dataframe import (
    columns_from_list,
    NarwhalsType,
    safe_height,
    lazy_backend,
    apply_expr,
)
from ..utilities.compress import compress_df
from ..utilities.logging import fail

#   SRMI modules
from .selection import Selection
from .parameters import Parameters
from . import imputer as own_model
from .utilities.group_sets import as_given, group_columns, group_sets
from .utilities.leaf_donor_matching import has_leaves
from .utilities.match_targets import with_target

from ..serializable import Serializable
from .. import logger


def default_parameters(modeltype: Variable.ModelType, impute_var: str) -> dict:
    """
    The parameters of a Variable that doesn't set any: Parameters.{modeltype}()
    with its defaults. An error for the types that can't work without them.
    An SRMI.Imputer that makes its own draws has none.
    """
    if isinstance(modeltype, own_model.Imputer):
        return {} if own_model.draws(modeltype) else Parameters.Imputer()
    required = {
        "HotDeck": "model_list=[...]",
        "StatMatch": "model_list=[...]",
        "SklearnModel": "factory=...",
        "OrderedCategorical": "categories=[...]",
    }.get(modeltype.name)
    if required is not None:
        fail(
            f"{impute_var}: ModelType.{modeltype.name} needs "
            f"parameters=Parameters.{modeltype.name}({required})"
        )
    return getattr(Parameters, modeltype.name)()


def yes_no_parameters(modeltype, parameters: dict, donate_list: list[str] | None = None) -> dict | None:
    """
    The same model's parameters for a yes/no, instead of the amount or category
    that they were for. donate_list: what its donors give, instead of what
    they gave for that. None if this model can't be used for a yes/no.
    """
    parameters = dict(parameters)
    if isinstance(modeltype, own_model.Imputer):
        #   The same model, fit to a True/False variable
        if own_model.draws(modeltype):
            return parameters
        #   (an amount with error=Random has none of pmm's settings)
        parameters = {**Parameters.pmm(), **parameters, "error": Parameters.ErrorDraw.pmm}
    elif modeltype == Variable.ModelType.LightGBM:
        parameters["parameters"] = {**(parameters.get("parameters") or {}), "objective": "binary"}
        #   (with any quantiles, it would be a quantile regression)
        parameters["quantiles"] = []
    elif modeltype == Variable.ModelType.Regression:
        parameters["model"] = Parameters.RegressionModel.Logit
    else:
        return None
    if donate_list is not None:
        parameters["donate_list"] = donate_list
    return parameters


class Variable(Serializable):
    """
    One column to impute, and how: its model, predictors, universe and
    any steps around it.

    Related settings are grouped into option objects: Variable.Sample
    (which rows), Variable.Transforms (your own steps before and after),
    Variable.Predictors (keeping columns in or out of the model).
    Variable.two_part() and Variable.shared_value() build several
    Variables at once for amounts with many zeros and for values a couple
    often holds jointly.

    Examples
    --------
    >>> Variable(
    ...     impute_var="earnings",
    ...     model=["age", "x", "hours"],
    ...     parent="employed",
    ...     modeltype=Variable.ModelType.LightGBM,
    ...     parameters=Parameters.LightGBM(),
    ... )
    """

    _save_suffix = "srmi.variable"

    #   Old flat setting names, now on the option objects. Setting one would
    #       otherwise just add an unused attribute, so it fails instead.
    _moved_settings = {
        "Where": "sample.Where",
        "Where_impute": "sample.Where_impute",
        "Where_impute_original": "sample.Where_impute_original",
        "Where_predict": "sample.Where_predict",
        "Where_predict_only_when_not_imputed": "sample.Where_predict_only_when_not_imputed",
        "bimpute_if_missing": "sample.bimpute_if_missing",
        "preFunctions": "transforms.pre",
        "postFunctions": "transforms.post",
        "preFunctions_initialize_implicate": "transforms.pre_initialize",
        "postFunctions_finalize_implicate": "transforms.post_finalize",
        "predictors_exclude": "predictors.exclude",
        "predictors_exclude_first_iteration": "predictors.exclude_first_iteration",
        "predictors_require": "predictors.require",
    }

    def __setattr__(self, name, value):
        if name in Variable._moved_settings:
            fail(
                f"Variable.{name} was removed - set "
                f"Variable.{Variable._moved_settings[name]} instead",
                error=AttributeError,
            )
        super().__setattr__(name, value)

    class ModelType(Enum):
        """
        The model that imputes a variable. Pair each with its Parameters
        function: Regression with Parameters.Regression() (predictive mean
        matching by default), LightGBM with Parameters.LightGBM(), HotDeck with
        Parameters.HotDeck(), StatMatch with Parameters.StatMatch(),
        RandomForest, XGBoost, CatBoost and SklearnModel with the
        Parameters function of the same name, Multinomial and
        OrderedCategorical with theirs, and TwoSampleRegression with
        Parameters.TwoSampleRegression().
        """

        #   Predict y with lightgbm, then impute according to passed parameters
        LightGBM = 1

        #   Basic hot deck imputation (carrying arrays from prior observations)
        HotDeck = 2
        #   Stat match is theoretically ~= hot deck, but imputes are
        #       drawn from random sorts of the data and joins
        StatMatch = 3

        #   qreg = 4

        #   Predict y by regression (OLS or Logit), then impute according to
        #       passed parameters - predictive mean matching on the
        #       prediction by default (Parameters.Regression(error=
        #       ErrorDraw.pmm), with knearest etc. from Parameters.pmm())
        Regression = 5

        #   Fit an OLS/Logit regression on one sample, bin the predicted
        #       yhat into percentile groups, and impute by drawing from
        #       the EMPIRICAL distribution of y within each bin - never a
        #       value donated from another recipient row (unlike
        #       pmm/leaf). The fitted model can be persisted (plain
        #       CSV/JSON, never pickle) and reloaded to impute a second,
        #       genuinely separate sample later - see
        #       Parameters.TwoSampleRegression() and
        #       Impute.two_sample_regression().
        TwoSampleRegression = 6
        #   rifreg = 7
        #   quantile_spacing = 8

        #   Predict y with a mean-regression sklearn-compatible estimator
        #       (RandomForestRegressor/XGBRegressor/CatBoostRegressor/your
        #       own), then impute the same way Regression does - see
        #       Parameters.RandomForest()/XGBoost()/CatBoost()/SklearnModel()
        RandomForest = 10
        XGBoost = 11
        CatBoost = 12
        SklearnModel = 13

        #   Predict an unordered categorical y (3+ levels) with a
        #       RandomForestClassifier, and impute with a hot deck where
        #       the cells are the leaves of a tree, a random one for each
        #       recipient (see
        #       imputation/utilities/leaf_donor_matching.py). Unlike
        #       RandomForest/XGBoost/CatBoost/SklearnModel above, this is
        #       classification, not mean regression - it doesn't reuse
        #       _run_regression at all. See Parameters.Multinomial().
        Multinomial = 14

        #   Predict an ORDERED categorical y (e.g. education level, a
        #       Likert scale): Multinomial's hot deck, with trees that use
        #       the order, or a regression of the categories' ranks and
        #       matching on it. See Parameters.OrderedCategorical().
        OrderedCategorical = 15

    class Class(Enum):
        """
        A variable's statistical TYPE (separate from ModelType, which
        picks - a specific fitting algorithm for that type). Used by
        SRMI.simple_model()/utilities/auto_detect.py to pick a sensible
        default ModelType per variable: binary/continuous can be told
        apart automatically (dtype/0-1-only check); ordered_categorical
        and unordered_categorical can never be inferred from the data
        alone (there's no way to know intended category order, or that
        a numeric-looking column is really a category code, without
        being told) - a variable of either categorical kind always
        needs an explicit Class declaration.
        """

        binary = 1
        continuous = 2
        ordered_categorical = 3
        unordered_categorical = 4

    class PrePost:
        """
        Namespace within Variable class for handling pre and post
            imputation operations.

        Currently that can be:
            1) a Narwhals Expr (NarwhalsExpression)
                which is anything you can put in nw.from_native(df).with_columns()
            2) a python function handle and parameters
                which allows you to call an arbitrary function
        """

        class NarwhalsExpression(Serializable):
            def __init__(self, expression: list[nw.Expr] | nw.Expr):
                """
                Pass the call information to call before or after an imputation step

                Parameters
                ----------
                expression:list[nw.Expr] | nw.Expr
                    A narwhals with_columns expression or list of expressions

                Returns
                -------
                None.

                """

                self.expression = expression

        

            def call(self, df: IntoFrameT) -> IntoFrameT:
                # """
                # Call the specific pre-post function.

                # Parameters
                # ----------
                # df : IntoFrameT
                #     The current implicate data.

                # Returns
                # -------
                # IntoFrameT (data) to return as updated implicate data

                # """
                return nw.from_native(df).with_columns(self.expression).to_native()
        class PolarsExpression(Serializable):
            def __init__(self, expression: list[pl.Expr] | pl.Expr):
                """
                Pass the call information to call before or after an imputation step

                Parameters
                ----------
                expression:list[pl.Expr] | pl.Expr
                    A polars with_columns expression or list of expressions.
                    Only usable when the imputation data is polars - on
                    any other backend, use a narwhals expression.

                Returns
                -------
                None.

                """

                self.expression = expression

        

            def call(self, df: IntoFrameT) -> IntoFrameT:
                # """
                # Call the specific pre-post function.

                # Parameters
                # ----------
                # df : IntoFrameT
                #     The current implicate data.

                # Returns
                # -------
                # IntoFrameT (data) to return as updated implicate data

                # """

                #   Runs natively on polars data; raises on any other
                #   backend rather than converting the frame to polars.
                return apply_expr(df, "with_columns", self.expression)

        class Function:
            def __init__(
                self,
                delegate,
                parameters: dict | None = None,
                initialize: bool = False,
                df_variable: str = "",
            ):
                """
                Pass the call information to call before or after an imputation step

                Parameters
                ----------
                delegate : function handle
                    Function to be called
                parameters : dict | None, optional
                    Parameters that don't change with each call. The default is None.
                df_variable : str, optional
                    parameters[df_variable] to pass into the function.
                    The assumption is that anything that needs to happen pre/post
                    imputation needs the data.  The default is "df".

                Returns
                -------
                None.

                """

                if df_variable == "":
                    if initialize:
                        df_variable = "implicate"
                    else:
                        df_variable = "df"

                if parameters is None:
                    parameters = {}

                self.delegate = delegate
                self.parameters = parameters
                self.df_variable = df_variable

            def call(self, df: IntoFrameT) -> IntoFrameT:
                # """
                # Call the specific pre-post function.

                # Parameters
                # ----------
                # df : IntoFrameT
                #     The current implicate data.

                # Returns
                # -------
                # Lazy/DataFrame to return as updated implicate data

                # """
                if self.df_variable != "":
                    self.parameters[self.df_variable] = df
                df = self.delegate(**self.parameters)

                if self.df_variable != "":
                    del self.parameters[self.df_variable]

                return df

    class Sample(Serializable):
        """Which rows this variable's imputation applies to."""

        _save_suffix = "variable.sample"

        def __init__(
            self,
            Where: nw.Expr | None = None,
            Where_impute: nw.Expr | None = None,
            Where_predict: nw.Expr | None = None,
            Where_predict_only_when_not_imputed: bool = True,
            bimpute_if_missing: bool = True,
        ):
            """
            Parameters
            ----------
            Where : nw.Expr, optional
                Condition to restrict sample for this imputation. The default is None.
            Where_impute : nw.Expr, optional
                Define the set of observations to be imputed, in addition
                to bimpute_if_missing | Where. The default is None.
            Where_predict : nw.Expr, optional
                Define the set of observations for the prediction | Where. The default is None.
            Where_predict_only_when_not_imputed : bool, optional
                Fit the model and draw donors only from rows whose value was
                observed, not imputed in an earlier iteration. The default
                is True, as in mice (its ry) and SRMI: each variable's model
                uses the other variables' current imputations as predictors,
                but never its own imputations as the outcome. False also
                fits to and donates from this variable's previous
                imputations (non-standard - recipients then partly copy
                each other and the chain mixes more slowly). Rows count as
                imputed through the bimpute_if_missing flag; rows added by
                Where_impute alone aren't flagged.
            bimpute_if_missing : bool, optional
                Make an imputation condition that the variable is initially missing.
                The default is True.
            """
            self.Where = Where
            self.Where_impute_original = Where_impute
            self.Where_impute = Where_impute
            self.Where_predict = Where_predict
            self.Where_predict_only_when_not_imputed = (
                Where_predict_only_when_not_imputed
            )
            self.bimpute_if_missing = bimpute_if_missing

        def with_Where(self, value: nw.Expr | None) -> Variable.Sample:
            return self._with(Where=value)

        def with_Where_impute(self, value: nw.Expr | None) -> Variable.Sample:
            #   Where_impute_original tracks the pristine (pre where_impute_add_flag)
            #   value - setting a new Where_impute here is a fresh user-specified
            #   value, so both move together, matching __init__'s behavior.
            return self._with(Where_impute=value, Where_impute_original=value)

    class Transforms(Serializable):
        """
        Operations to run before/after this variable's imputation each
        iteration (pre/post), plus once-only bookends around the whole
        implicate (pre_initialize before the first iteration,
        post_finalize after the last).
        """

        _save_suffix = "variable.transforms"

        def __init__(
            self,
            pre: list[
                Variable.PrePost.Function | Variable.PrePost.NarwhalsExpression | Variable.PrePost.PolarsExpression | nw.Expr | pl.Expr
            ]
            | Variable.PrePost.Function
            | Variable.PrePost.NarwhalsExpression
            | nw.Expr
            | None = None,
            post: list[
                Variable.PrePost.Function | Variable.PrePost.NarwhalsExpression | Variable.PrePost.PolarsExpression | nw.Expr | pl.Expr
            ]
            | Variable.PrePost.Function
            | Variable.PrePost.NarwhalsExpression
            | nw.Expr
            | None = None,
            pre_initialize: list[
                Variable.PrePost.Function | Variable.PrePost.NarwhalsExpression | Variable.PrePost.PolarsExpression | nw.Expr | pl.Expr
            ]
            | Variable.PrePost.Function
            | Variable.PrePost.NarwhalsExpression
            | nw.Expr
            | None = None,
            post_finalize: list[
                Variable.PrePost.Function | Variable.PrePost.NarwhalsExpression | Variable.PrePost.PolarsExpression | nw.Expr | pl.Expr
            ]
            | Variable.PrePost.Function
            | Variable.PrePost.NarwhalsExpression
            | Variable.PrePost.PolarsExpression
            | nw.Expr
            | pl.Expr
            | None = None,
            post_between_draws: bool = False,
        ):
            """
            Parameters
            ----------
            pre : list, optional
                Any operations to run before this imputation at each iteration.
                Also before the run, on the starting data, if its predictors
                are selected or its settings tuned then. The default is None.
            post : list, optional
                Any operations to run after this imputation at each iteration.
                The default is None.
            post_between_draws : bool, optional
                With within-unit rounds (members drawn one at a time), also
                run post between the rounds, as the group features are, so
                a column post derives from this variable (a parent's value
                on a child's row, the other members' total of several
                items) sees the members already drawn. post must then be
                safe to repeat. The default is False: once, at the end.
            pre_initialize : list, optional
                Any operations to run before this imputation ONLY ONCE before running
                the first implicate. If it's a function, it will expect the implicate
                to be passed in. The default is None.
            post_finalize : list, optional
                Any operations to run ONLY ONCE, after the implicate's LAST
                iteration completes (the mirror image of pre_initialize -
                once at the end instead of once at the start). Unlike
                pre_initialize, these use the same calling convention as
                pre/post: a function receives/returns df, not the
                implicate. Runs once per implicate (not once across the
                whole SRMI run), in variable order, so it's a deterministic
                place to do one-time cleanup a variable's own imputation
                needed but that shouldn't be repeated every iteration or
                show up in the final output - e.g. dropping a scaffolding
                column another variable's pre/pre_initialize created only
                to drive that variable's own donor matching. Not called
                again on a resumed run that finds the implicate already
                complete. The default is None.
            """
            self.pre = Variable._parse_pre_post_function_inputs(pre)
            self.post = Variable._parse_pre_post_function_inputs(post)
            self.post_between_draws = post_between_draws
            self.post_finalize = Variable._parse_pre_post_function_inputs(post_finalize)
            self.pre_initialize = Variable._parse_pre_post_function_inputs(
                pre_initialize
            )

    class Predictors(Serializable):
        """Which predictor variables enter (or are forced into/out of) this variable's model."""

        _save_suffix = "variable.predictors"

        def __init__(
            self,
            exclude: list = None,
            exclude_first_iteration: list = None,
            require: list = None,
        ):
            """
            Parameters
            ----------
            exclude : list, optional
                What to exclude from the model. The default is None.
            exclude_first_iteration : list, optional
                More predictors to leave out of the first iteration only (say,
                a column derived from a variable not imputed yet). Variables
                not imputed yet are left out automatically. The default is None.
            require : list, optional
                What to include no matter what. The default is None.
            """
            if exclude is None:
                exclude = []
            self.exclude = exclude

            if exclude_first_iteration is None:
                exclude_first_iteration = []
            self.exclude_first_iteration = exclude_first_iteration

            self.require = require

        def with_exclude(self, value: list | None) -> Variable.Predictors:
            return self._with(exclude=value if value is not None else [])

    def __init__(
        self,
        impute_var: str = "",
        header: str = "",
        model: str = "",
        modelfunction=None,
        modeltype: ModelType = None,
        parameters: dict = None,
        selection: Selection = None,
        preselection: Selection = None,
        By: list = None,
        sample: Variable.Sample = None,
        transforms: Variable.Transforms = None,
        predictors: Variable.Predictors = None,
        unit: str | None = None,
        within_unit: bool | str | None = None,
        parent: str | None = None,
        no_value=None,
    ):
        """
        Parameters
        ----------
        impute_var : str
            Variable to be imputed
        header : str, optional
            Just a header to write to the log when this variable comes up. The default is "".
        model : str | list[str], optional
            The predictors: a list of column names or an R-style formula
            ("~age + x + C(region)"). By default "", which uses
            SRMI.Defaults(model=...).
        modelfunction : function delegate, optional
            For a model of your own, use modeltype= with an SRMI.Imputer instead.
            This replaces the whole imputation step: it's called as
            modelfunction(impute, df=df), with SRMI's internal Impute object and
            the full data (or one By group's), and returns that data with the
            variable imputed.
        modeltype : Variable.ModelType | SRMI.Imputer, optional
            The model, e.g. Variable.ModelType.LightGBM. By default None,
            which uses SRMI.Defaults(modeltype=...).
        parameters : Parameters, optional
            The model's settings, from the Parameters function that
            matches modeltype (Parameters.LightGBM(), Parameters.Regression(),
            ...). By default None, which uses SRMI.Defaults(parameters=...) if
            it's for the same modeltype, or else that function's defaults.
        selection : Selection, optional
            Variable selection run within each imputation (e.g. lasso). By
            default None, which uses SRMI.Defaults(selection=...).
        preselection : Selection, optional
            Variable selection run once, before the first iteration, to
            prune the predictors. By default None, which uses
            SRMI.Defaults(preselection=...).
        By : list[str], optional
            Fit separate models within each combination of these columns
            (e.g. ["state"]).
        sample : Variable.Sample, optional
            Which rows this variable's imputation applies to. The default is Variable.Sample().
        transforms : Variable.Transforms, optional
            Pre/post-imputation operations. The default is Variable.Transforms().
        predictors : Variable.Predictors, optional
            Predictor inclusion/exclusion control. The default is Variable.Predictors().
        unit : str, optional
            A unit-level variable: the name of an SRMI group with a
            representative. Fit and drawn on the representatives' rows only,
            then copied to every member. The default is None (row-level).
        within_unit : bool | str, optional
            Member-by-member draws within a group. None (default): automatic -
            when this variable's own group features are in its model, its
            recipients are drawn member by member over the largest of those
            groups. False: draw everyone at once. A group name: rounds over
            that group.
        parent : str, optional
            A boolean column whose "yes" defines this variable's universe
            (ern_se needs ern_yn). SRMI restricts donors and recipients to
            the parent's "yes", sets this variable to `no_value` wherever the
            parent is currently "no" (before each imputation), and drops
            from each variable's predictors its ancestors (constant in its
            universe) and descendants (defined only inside its universe).
            Parents must be imputed first; chains need nothing more.
        no_value : optional
            The value where the parent is "no". The default (None) is False
            for a boolean variable and 0 for a numeric one.
        """

        self.impute_var = impute_var
        self.parent = parent
        self.no_value = no_value
        #   two_part sets its amount's universe itself
        self._universe_set = False
        self.header = header

        self.sample = sample if sample is not None else Variable.Sample()
        self.transforms = transforms if transforms is not None else Variable.Transforms()
        self.predictors = predictors if predictors is not None else Variable.Predictors()
        self.unit = unit
        self.within_unit = within_unit

        #   The survey weight - one per SRMI, not a Variable option: set from
        #       SRMI.Defaults(weight=...) by SRMI.AddVariable
        self.weight = ""
        self.model = model

        self.selection = selection

        if preselection is not None:
            preselection.preselection = True

        self.preselection = preselection
        own_model.check(modeltype, impute_var)
        self.modeltype = modeltype
        self.modelfunction = modelfunction

        if parameters is None:
            parameters = {}

        self.parameters = parameters

        if By is None:
            By = []
        if type(By) is str:
            By = [By]
        self.By = By

        #   Set later
        self.imputation_flag = ""

        #   The columns that are categories (SRMI(categorical=, ordered=) and
        #       add_category()): {name: the categories from lowest to highest,
        #       [] for numbers in their own order, or None if there's no order}
        self.categories = {}

        #   What SRMI fills in, from add()'s options and the other variables:
        #   - the question it was made for (a step in imputing it has another name)
        self.question = None
        #   - whether its model gets every predictor, what to add to that, and whether
        #       it goes in the other variables' models (if not, only in group_levels=)
        self.predict_from_everything = False
        self.also_predict_from = []
        self.in_every_model = True
        #   - whose answers are in its model: {group: variables}, and whether the
        #       others' answers to the same question are
        self.household = {}
        self.same_question = True
        #   - same_as=: [this variable, the other one]
        self.same_as = None
        #   - whether add() gave it a universe (None: only if it has a parent)
        self.has_universe = None
        #   - what else changes when it's imputed (see groups.changed_by()): larger
        #       groups, {group: [values, groups]}; variables only asked after it; and others
        self.group_lookup = {}
        self.asked_after = []
        self.group_refresh = []
        #   - what its donors also give: {variable: its y/n}, and {larger group: the
        #       variable it goes with}
        self.follow_ups = {}
        self.donated_groups = {}
        #   - which member it's for, when a group's members are drawn separately
        self.roles = None
        #   - (the category, the step), for a step of an ordered category
        self.step_of = None

        #   No selection/pre-selection on hot deck, stat match, or a
        #       two-sample regression that's just reloading a previously
        #       persisted model (load_from_save) - there's no model
        #       sample present in this run at all to select against.
        no_selection = self.modeltype in [
            Variable.ModelType.HotDeck,
            Variable.ModelType.StatMatch,
        ] or (
            self.modeltype == Variable.ModelType.TwoSampleRegression
            and self.parameters.get("load_from_save", False)
        )
        if no_selection:
            #   logger.info(f"      Setting preselection to {Selection.Method.No} for {self.impute_var}, no selection for {self.modeltype}")
            self.preselection = Selection(method=Selection.Method.No)
            #   logger.info(f"      Setting selection to {Selection.Method.No} for {self.impute_var}, no selection for {self.modeltype}")
            self.selection = Selection(method=Selection.Method.No)

    @staticmethod
    def shared_value(df, variable, groups, group, **kwargs):
        """
        Split a variable that couples often hold at the same value (a joint
        account) into three Variables: the first member's value, whether
        the second member's value is the same, and the second member's
        value when it isn't.

        Parameters
        ----------
        df : IntoFrameT
            The data (the roles come from which values are missing).
        variable : Variable
            The variable to split, e.g. the amount from two_part().
        groups : dict[str, SRMI.Group]
            The groups you pass to SRMI.
        group : str
            The pair group (from SRMI.Group.pairs()), with the variable
            in its sources.
        **kwargs
            eq_model, eq_modeltype, eq_parameters: the model for "is it the
            same?". See groups.shared_value.

        Returns
        -------
        tuple[IntoFrameT, list[Variable]]
            df with role columns added (pass this df to SRMI), and the
            three Variables to put in the variable list.

        Examples
        --------
        >>> df, (v_yn, v_amount) = Variable.two_part(df, "interest", ...)
        >>> df, interest_draws = Variable.shared_value(df, v_amount, groups, "couple")
        >>> variables = [v_yn, *interest_draws]
        """
        from .groups import shared_value

        return shared_value(df, variable, groups, group, **kwargs)

    @classmethod
    def two_part(
        cls,
        df: IntoFrameT,
        impute_var: str,
        model: list[str] | str,
        modeltype: Variable.ModelType = ModelType.Regression,
        parameters: dict | None = None,
        yn_model: list[str] | str | None = None,
        yn_modeltype: Variable.ModelType | None = None,
        yn_parameters: dict | None = None,
        yn_var: str | None = None,
        yn_missing: nw.Expr | None = None,
        value_if_no: float | None = 0,
        By: list[str] | str | None = None,
        unit: str | None = None,
        within_unit: bool | str | None = None,
        parent: str | None = None,
        sample: Variable.Sample | None = None,
    ) -> tuple[IntoFrameT, list[Variable]]:
        """
        Shortcut for semicontinuous (point mass at zero + continuous)
        two-part imputation: a binary y/n ("is impute_var nonzero")
        variable, imputed first, then impute_var itself, restricted to
        the y/n==True population - the standard two-part/hurdle approach
        (as opposed to just PMM/leaf-matching the raw variable directly,
        which reproduces the point mass for free but assumes a single
        model/predictor set explains both the participation and
        intensity margins - see the two_part design discussion this
        wraps up).

        Takes df (needed to derive the y/n column - see below) and
        returns (df, variables): df with the y/n column added, and a
        plain list, always safe to `variables.extend(...)` or loop over
        - normally `[yn_variable, value_variable]` (order matters: yn
        must precede value in your SRMI variables list, so value sees
        this iteration's fresh yn draw, not last iteration's), but
        sometimes shorter - see yn_var and the HotDeck/StatMatch note
        below. Use the RETURNED df (not your original) to construct
        SRMI - SRMI.__init__ needs every impute_var to already exist as
        a real column up front, even the y/n one, so it can't be created
        lazily via a hook the way the per-iteration consistency fixups
        below are.

        Mechanics (mostly via existing Variable.Transforms hooks, no
        per-call special-casing in impute.py):
          - If creating y/n (yn_var not given): the column is derived
            once, right here, straight into the returned df (not via
            pre_initialize - the derivation is a fixed function of df's
            own observed values, identical for every implicate, so
            there's nothing to recompute per-implicate): null wherever
            impute_var is null (or, if yn_missing is given, ALSO
            wherever that expression is true - additive, never
            narrower, since a null impute_var can never tell us whether
            y/n was really True or False), else impute_var !=
            value_if_no.
          - If yn_var IS given: any null yn_var on a row where
            impute_var is observed is filled in first (impute_var !=
            value_if_no, or simply True when value_if_no is None -
            determined, not missing; imputing it instead would
            overwrite the observed value), so only rows missing both
            remain yn-missing.
          - If yn_var IS given but still has missing values of its own:
            value_variable's Where (below) would otherwise silently
            exclude those rows from ever being touched at all (a null
            never satisfies a boolean filter) - so a real yn_variable
            still gets built for it, using the same modeltype/
            parameters derivation as the create-our-own case, just
            reading/imputing the caller's own column in place rather
            than deriving it, and never dropping it at the end (not
            ours to clean up). If yn_var has no missing values at all,
            none of this applies - value_variable alone is returned.
          - Whenever a real yn_variable is built (either case above)
            and its own donation is genuine (pmm/leaf, or HotDeck/
            StatMatch - always donation-based), impute_var itself rides
            along in its donate_list - so a row whose y/n was just
            resolved gets its value from that SAME matched donor,
            rather than from a possibly different one value_variable's
            own later pass would find. A harmless no-op when yn's error
            draw is Random instead, which never donates anything.
          - value_variable.sample.Where restricts value's donor pool AND
            recipients to yn==True rows.
          - value_variable.transforms.pre runs every iteration, before
            value's own fit/donation: wherever yn is currently True but
            value == value_if_no (stale from a prior iteration when yn
            was False), null it out (so it's a genuine recipient again
            this iteration); wherever yn is currently False, force value
            to value_if_no. With value_if_no=None a stale "no" is
            already null, so a "yes" row's observed value is never
            touched - even 0, or log(1).
          - yn_variable.transforms.post_finalize drops the scratch y/n
            column once, after the implicate's last iteration - only
            when this function created it (see yn_var).

        Parameters
        ----------
        df : IntoFrameT
            Source data - read to derive the y/n column, and to return
            the augmented copy you should actually build SRMI from.
        impute_var : str
            The semicontinuous target.
        model : list[str] | str
            Predictors for impute_var (value). Also yn's predictors,
            unless yn_model overrides them.
        modeltype : Variable.ModelType, optional
            value's modeltype. Supported: Regression, pmm, LightGBM
            (fit a real Logit/binary-objective variant for yn);
            RandomForest, XGBoost, CatBoost, SklearnModel (yn reuses the
            SAME estimator factory via ModelType.OrderedCategorical
            with categories=[False, True] - no regressor/classifier
            estimator swap, which isn't generically possible: sklearn/
            XGBoost/CatBoost each have model-family-specific
            hyperparameters, like criterion/objective/loss_function,
            that don't transfer across that boundary, and there's no
            way to do it at all for SklearnModel's arbitrary factory);
            HotDeck, StatMatch (donation doesn't care about target
            dtype, no swap needed - see the collapse behavior below);
            TwoSampleRegression (yn is a Logit with is_boolean=True and
            the same other settings. With path_save, each of the two is
            saved in its own folder, and load_from_save loads both).
            Anything else (Multinomial, OrderedCategorical) raises -
            not semicontinuous-shaped as value's own type. By default
            Variable.ModelType.Regression.
        parameters : dict, optional
            value's parameters (e.g. Parameters.RandomForest(...)). By
            default None, the defaults of modeltype's Parameters function.
        yn_model : list[str] | str | None, optional
            Predictors for yn, if they should differ from model - the
            participation and intensity margins often don't share
            predictors/mechanism. By default None (same as model).
        yn_modeltype : Variable.ModelType | None, optional
            Explicit override for yn's modeltype - pass together with
            yn_parameters for full manual control. By default None
            (derived from modeltype per the modeltype docstring above).
        yn_parameters : dict | None, optional
            Explicit override for yn's parameters. If given without
            yn_modeltype, yn_modeltype defaults to modeltype (or
            OrderedCategorical, if modeltype is one of the four that
            reuse it) rather than being derived further - if you're
            supplying parameters yourself, supply the modeltype too if
            it's not that default. By default None (derived).
        yn_var : str | None, optional
            Reuse an existing y/n column instead of deriving one from
            impute_var. If it's already fully observed, this function
            builds ONLY value_variable (a 1-item list), restricted to
            yn_var==True. If it still has missing values of its own,
            this function ALSO builds a yn_variable to resolve them
            (using the same modeltype/yn_modeltype/yn_parameters
            derivation as the create-our-own case - see the mechanics
            note above), so the returned list is still
            [yn_variable, value_variable] in that case - it's only
            "your own concern" when there's genuinely nothing left for
            it to do. Never dropped at the end either way - it's your
            column. By default None (create one, named
            f"___{impute_var}_yn___").
        yn_missing : nw.Expr | None, optional
            Only meaningful when yn_var is not given. Rows where this is
            true are ALSO treated as yn-missing, on top of
            impute_var.is_null() (additive, not a replacement - see the
            mechanics note above for why). By default None.
        value_if_no : float | None, optional
            The value that means "no": what value is on yn==False rows
            (forced every iteration), and how y/n is read from an
            observed value (yn = value != value_if_no). By default 0.
            None means "no" is missing: value is null on yn==False rows,
            and any observed value - 0 included - means yes. Use None
            when 0 is a real value for some yes rows (hours of someone
            with a job but on leave, or a log-transformed amount, where
            log(1) == 0). Needs yn_var with None: a null value alone
            can't tell "no" from missing.
        By : list[str] | str | None, optional
            Applied identically to both variables. By default None.
        parent : str, optional
            The y/n's parent (see Variable(parent=...)). The amount's parent
            is the y/n. By default None.
        unit, within_unit : optional
            Variable(unit=..., within_unit=...), applied to both variables.
        sample : Variable.Sample, optional
            The y/n's sample, e.g. Variable.Sample(Where=nw.col("age") >= 62)
            for a question only asked of people that old. The amount's
            sample is the y/n's "yes". By default None (everyone).

        Returns
        -------
        tuple[IntoFrameT, list[Variable]]
            (df, variables) - df augmented with the y/n column when
            this function created one; when yn_var was given, df with
            any null yn_var filled in wherever impute_var is observed
            (yn_var = impute_var != value_if_no there - determined, not
            missing);
            variables is [yn_variable, value_variable] normally,
            [value_variable] alone only when either (a) yn_var was given
            and is already fully observed (nothing left for a
            yn_variable to do), or (b) modeltype is HotDeck/StatMatch
            and there's no signal at all (no yn_var, yn_missing,
            yn_model, yn_modeltype, or yn_parameters) that the two
            margins should be modeled differently - a single donation
            pass on value, unrestricted, already reproduces the point
            mass for free in that case, so a redundant yn model is
            skipped (with a warning).
        """
        direct_swap = (
            Variable.ModelType.Regression,
            Variable.ModelType.LightGBM,
        )
        ordered_categorical_reuse = (
            Variable.ModelType.RandomForest,
            Variable.ModelType.XGBoost,
            Variable.ModelType.CatBoost,
            Variable.ModelType.SklearnModel,
        )
        trivial_reuse = (Variable.ModelType.HotDeck, Variable.ModelType.StatMatch)
        two_sample = modeltype == Variable.ModelType.TwoSampleRegression
        supported = (
            *direct_swap,
            *ordered_categorical_reuse,
            *trivial_reuse,
            Variable.ModelType.TwoSampleRegression,
        )
        own_model.check(modeltype, impute_var)
        is_own_model = isinstance(modeltype, own_model.Imputer)

        if modeltype not in supported and not is_own_model:
            fail(
                f"Variable.two_part(): modeltype={modeltype} isn't a "
                f"semicontinuous-shaped mean-regression/donation "
                f"modeltype - supported: {[m.name for m in supported]}."
            )

        if not parameters:
            parameters = default_parameters(modeltype, impute_var)
        if two_sample and parameters.get("is_boolean"):
            fail(
                f"{impute_var}: two_part() with TwoSampleRegression(is_boolean=True) - parameters= is for the "
                "amount, which isn't a y/n. Leave out is_boolean (yn_parameters= is for the y/n)"
            )

        no_yn_signal = (
            yn_var is None
            and yn_missing is None
            and yn_model is None
            and yn_modeltype is None
            and yn_parameters is None
        )

        if modeltype in trivial_reuse and no_yn_signal:
            message = (
                f"{impute_var}: two_part() with modeltype={modeltype.name} "
                f"and no yn_var/yn_missing/yn_model/yn_modeltype/"
                f"yn_parameters given - there's no signal that the y/n and "
                f"value margins should be modeled differently, and "
                f"donation-based matching (HotDeck/StatMatch) doesn't care "
                f"about the target's dtype either way, so a separate y/n "
                f"model would be redundant here. Imputing value directly, "
                f"unrestricted, instead."
            )
            logger.warning(message)
            return (
                df,
                [
                    Variable(
                        impute_var=impute_var,
                        model=model,
                                    By=By,
            unit=unit,
            within_unit=within_unit,
                        modeltype=modeltype,
                        parameters=parameters,
                        parent=parent,
                        sample=sample,
                    )
                ],
            )

        #   yn_col/creating: yn_var given means the CALLER'S OWN column -
        #       we never overwrite its values with the derived formula,
        #       and never drop it. But it might still have missing
        #       values of its own (not yet resolved) - Where=nw.col(...)
        #       below excludes a null row entirely (from both value's
        #       donor pool AND recipients), so if we did nothing further
        #       those rows would silently never get EITHER yn or value
        #       filled in. So: if yn_var has its own missingness, we
        #       still need a real yn_variable (using yn_modeltype/
        #       yn_parameters, same derivation as the "create our own"
        #       case below) to resolve it - just without the derive-it-
        #       from-value formula and without post_finalize (it's not
        #       ours to clean up). If yn_var is already fully observed,
        #       none of that is needed - value_variable alone suffices,
        #       same as before.
        creating = yn_var is None
        yn_col = yn_var if yn_var is not None else f"___{impute_var}_yn___"
        yn_predictors = yn_model if yn_model is not None else model

        if creating and value_if_no is None:
            fail(
                f"{impute_var}: two_part(value_if_no=None) needs yn_var - "
                f"with 'no' stored as missing, a null {impute_var} can't "
                f"tell 'no' from a missing value, so y/n can't be derived "
                f"from it"
            )

        #   How an observed value reads as y/n: anything but value_if_no,
        #       or, when "no" is stored as missing, anything at all
        if value_if_no is None:
            value_is_yes = ~nw.col(impute_var).is_null()
            yes_rule = f"{impute_var} is not null"
        else:
            value_is_yes = nw.col(impute_var) != value_if_no
            yes_rule = f"{impute_var} != {value_if_no}"

        if not creating:
            #   Wherever impute_var is observed, y/n is determined by it
            #       (value_is_yes) - so a null yn_var there isn't
            #       genuinely missing. Fill it in up front, so yn's own
            #       missing rows are a subset of value's, exactly as in
            #       the create-our-own case. Left null, yn would be
            #       IMPUTED on those rows, and every outcome overwrites
            #       the observed value: yn drawn False -> the pre hook
            #       forces value to value_if_no; yn drawn True on an
            #       observed value_if_no -> the pre hook nulls it for
            #       re-imputation; yn drawn True on any other observed
            #       value -> yn's donate_list replaces it with the
            #       donor's value.
            nw_df = nw.from_native(df)
            yn_dtype = nw_df.collect_schema()[yn_col]
            yn_null = nw.col(yn_col).is_null()
            value_obs = ~nw.col(impute_var).is_null()
            yn_bool = nw.col(yn_col).cast(nw.Boolean)
            value_nonzero = value_is_yes
            counts = (
                nw_df.lazy()
                .select(
                    (yn_null & value_obs).sum().alias("n_fill"),
                    (yn_null & ~value_obs).sum().alias("n_missing"),
                    (~yn_null & value_obs & (yn_bool != value_nonzero))
                    .sum()
                    .alias("n_inconsistent"),
                )
                .collect()
                .rows(named=True)[0]
            )

            if counts["n_fill"] > 0:
                logger.info(
                    f"{impute_var}: filling {counts['n_fill']} missing "
                    f"{yn_col} value(s) from observed {impute_var} "
                    f"({yn_col} = {yes_rule})"
                )
                df = nw_df.with_columns(
                    nw.when(yn_null & value_obs)
                    .then(value_nonzero.cast(yn_dtype))
                    .otherwise(nw.col(yn_col))
                    .alias(yn_col)
                ).to_native()

            if counts["n_inconsistent"] > 0:
                logger.warning(
                    f"{impute_var}: {counts['n_inconsistent']} row(s) where "
                    f"observed {yn_col} disagrees with observed {impute_var} "
                    f"(by {yes_rule}) - {yn_col} wins: those "
                    f"{impute_var} values will be re-imputed or set to "
                    f"value_if_no ({value_if_no})."
                )

            yn_still_missing = counts["n_missing"] > 0
        else:
            yn_still_missing = True

        value_variable = Variable(
            impute_var=impute_var,
            model=model,
            By=By,
            unit=unit,
            within_unit=within_unit,
            modeltype=modeltype,
            parameters=parameters,
            sample=Variable.Sample(Where=nw.col(yn_col)),
            parent=yn_col,
            transforms=Variable.Transforms(
                pre=Variable.PrePost.Function(
                    _two_part_value_consistency,
                    parameters={
                        "yn_var": yn_col,
                        "value_var": impute_var,
                        "value_if_no": value_if_no,
                    },
                )
            ),
        )
        value_variable._universe_set = True

        if not yn_still_missing:
            #   yn_var was given and is already fully observed - nothing
            #       for a yn_variable to do, df is unchanged.
            return (df, [value_variable])

        if yn_parameters is not None:
            if yn_modeltype is None:
                yn_modeltype = (
                    Variable.ModelType.OrderedCategorical
                    if modeltype in ordered_categorical_reuse
                    else modeltype
                )
        elif isinstance(yn_modeltype, own_model.Imputer):
            yn_parameters = default_parameters(yn_modeltype, yn_var or impute_var)
        elif yn_modeltype is not None:
            fail(
                f"{impute_var}: two_part() got yn_modeltype without "
                f"yn_parameters - can't auto-derive parameters for a "
                f"modeltype different from value's own; pass "
                f"yn_parameters too."
            )
        elif is_own_model:
            yn_modeltype = modeltype
            yn_parameters = yes_no_parameters(modeltype, deepcopy(parameters), donate_list=[impute_var])
        elif two_sample:
            #   Its own version for a y/n, with the same settings. It's saved
            #       and loaded under its own name in the same folder
            yn_modeltype = modeltype
            yn_parameters = {
                **deepcopy(parameters),
                "is_boolean": True,
                "model": Parameters.RegressionModel.Logit,
                "draw_error": False,
            }
        elif modeltype in direct_swap:
            yn_modeltype = modeltype
            #   donate_list means "when you find a donor for THIS
            #       target, also carry these other variables from that
            #       same donor" - copied verbatim from value's own
            #       parameters, it would make yn's own (independent,
            #       generally different-donor) match ALSO donate those
            #       variables, only to have value's own pass silently
            #       overwrite that donation right after (value runs
            #       second) - wasted work at best, a confusing
            #       intermediate state at worst. donate_by (a shared
            #       grouping/restriction, not something donated) is
            #       fine to share and stays untouched. impute_var
            #       itself, though, DOES belong in yn's donate_list (see
            #       this function's own docstring on why) - when yn's
            #       own donation mechanism is real (pmm/leaf), this
            #       pulls value from the SAME matched donor as yn,
            #       right when yn itself is resolved, rather than value
            #       getting a possibly-different donor later from its
            #       own separate match; a no-op, harmlessly ignored, if
            #       yn ends up drawing via error=Random instead (which
            #       never donates anything at all).
            yn_parameters = yes_no_parameters(modeltype, deepcopy(parameters), donate_list=[impute_var])
        elif modeltype in ordered_categorical_reuse:
            yn_modeltype = Variable.ModelType.OrderedCategorical
            #   Same estimator factory, unmodified - no regressor/
            #       classifier swap (see this function's own docstring
            #       for why that's not generically possible). error only
            #       carries over if leaf - OrderedCategorical has no
            #       Random branch, and leaf is the only donation
            #       mechanism unaffected by ___prediction being a fitted
            #       rank rather than value's own scale. donate_list is
            #       [impute_var], not copied from value's own - see the
            #       direct_swap branch's comment above for why.
            value_error = parameters.get("error")
            yn_parameters = Parameters.OrderedCategorical(
                categories=[False, True],
                estimator=parameters.get("estimator"),
                categorical_feature=parameters.get("categorical_feature"),
                estimator_prepare_data=parameters.get("estimator_prepare_data"),
                donate_list=[impute_var],
                donate_by=parameters.get("donate_by"),
                knearest=parameters.get("knearest", 10),
                error=(
                    value_error
                    if value_error == Parameters.ErrorDraw.leaf
                    else Parameters.ErrorDraw.pmm
                ),
                cv_folds=parameters.get("cv_folds"),
            )
        else:
            #   trivial_reuse (HotDeck/StatMatch), and at least one
            #       yn_* signal was given, or yn_var's own missingness
            #       needs resolving - donation doesn't care about
            #       target dtype, so parameters copy over unchanged
            #       (EXCEPT donate_list, which becomes [impute_var] -
            #       see the direct_swap branch's comment above for why)
            #       UNLESS yn_model demands a different matching-cell
            #       spec, which lives inside parameters["model_list"]
            #       for these two, not Variable.model - rebuild it via
            #       Parameters.HotDeck() rather than trying to hand-edit
            #       the built dict. (Parameters.StatMatch() is just
            #       Parameters.HotDeck() under its own name, so this is
            #       correct either way.) HotDeck/StatMatch always
            #       genuinely donate (no error=Random escape hatch), so
            #       this is never a no-op here the way it can be for
            #       direct_swap.
            yn_modeltype = modeltype
            if yn_model is not None:
                yn_parameters = Parameters.HotDeck(
                    model_list=yn_model, donate_list=[impute_var]
                )
            else:
                yn_parameters = deepcopy(parameters)
                yn_parameters["donate_list"] = [impute_var]

        if creating:
            missing_expr = nw.col(impute_var).is_null()
            if yn_missing is not None:
                missing_expr = missing_expr | yn_missing

            yn_expr = (
                nw.when(missing_expr)
                .then(None)
                .otherwise(value_is_yes)
                .alias(yn_col)
            )
            df = nw.from_native(df).with_columns(yn_expr).to_native()

        yn_transforms = (
            Variable.Transforms(
                post_finalize=Variable.PrePost.Function(
                    _two_part_drop_yn, parameters={"yn_var": yn_col}
                ),
            )
            if creating
            else None
        )

        yn_variable = Variable(
            impute_var=yn_col,
            model=yn_predictors,
            By=By,
            unit=unit,
            within_unit=within_unit,
            modeltype=yn_modeltype,
            parameters=yn_parameters,
            transforms=yn_transforms,
            parent=parent,
            sample=sample,
        )
        #   The y/n's donor gives the amount too, so the group features of both
        #       change together: a partner never sees a new "no" with the old
        #       amount
        yn_variable.group_refresh = [impute_var]

        return (df, [yn_variable, value_variable])

    @staticmethod
    def _parse_pre_post_function_inputs(
        functions: list[
            Variable.PrePost.Function
            | Variable.PrePost.NarwhalsExpression
            | Variable.PrePost.PolarsExpression
            | nw.Expr
            | pl.Expr
            | list[nw.Expr]
        ]
        | Variable.PrePost.Function
        | Variable.PrePost.NarwhalsExpression
        | Variable.PrePost.PolarsExpression
        | nw.Expr
        | pl.Expr
        | None = None,
    ) -> list[Variable.PrePost.Function | Variable.PrePost.NarwhalsExpression | Variable.PrePost.PolarsExpression]:
        if functions is None:
            functions = []
        if type(functions) is not list:
            functions = [functions]

        final_functions = []
        for fi in functions:
            if type(fi) is nw.Expr:
                final_functions.append(Variable.PrePost.NarwhalsExpression(fi))
            elif type(fi) is pl.Expr:
                final_functions.append(Variable.PrePost.PolarsExpression(fi))
            elif type(fi) is list:
                for fi_sub in fi:
                    if type(fi_sub) is nw.Expr:
                        final_functions.append(Variable.PrePost.NarwhalsExpression(fi_sub))
                    elif type(fi_sub) is pl.Expr:
                        final_functions.append(Variable.PrePost.PolarsExpression(fi_sub))
                    else:
                        final_functions.append(fi_sub)
            else:
                final_functions.append(fi)
        return final_functions

    def exclude_variables_from_models(
        self, df: IntoFrameT, additional_exclude: list = None
    ):
        if additional_exclude is None:
            additional_exclude = []

        exclude_list = [self.impute_var] + self.predictors.exclude + additional_exclude

        #   Groups that aren't imputed yet (additional_exclude, in the first
        #       iteration): without any that are nested with them until they are
        sets = group_sets(self.parameters.get("group_levels"))
        ready = [levels for levels in sets if not set(levels) & set(additional_exclude)]
        if len(ready) < len(sets):
            self.parameters = {**self.parameters, "group_levels": as_given(ready)}

        if "donate_list" in list(self.parameters.keys()):
            if len(self.parameters["donate_list"]):
                exclude_list.extend(self.parameters["donate_list"])

        #   Exclude the variable itself from it's own model
        #       as well as any other items in variable.predictors_exclude

        #   hot deck models - exclude this variable
        if "model_list" in list(self.parameters.keys()):
            if type(self.parameters["model_list"]) is list:
                final_list = []
                for modeli in range(len(self.parameters["model_list"])):
                    if type(self.parameters["model_list"][modeli]) is str:
                        item = FormulaBuilder.exclude_variables(
                            exclude_list=exclude_list,
                            formula=self.parameters["model_list"][modeli],
                            df=df,
                        )

                        if item != "":
                            final_list.append(item)
                    elif type(self.parameters["model_list"][modeli]) is list:
                        #   Order-preserving difference (matches this
                        #   model_list entry's own predictor order)
                        #   rather than list(set(...)), which would
                        #   reorder based on Python's per-process
                        #   string hash randomization - this feeds the
                        #   model's own predictor column order.
                        item = [
                            v
                            for v in self.parameters["model_list"][modeli]
                            if v not in exclude_list
                        ]

                        if len(item) > 0:
                            final_list.append(item)

                self.parameters["model_list"] = final_list

        #   Exclude variables in the model
        if type(self.model) is str:
            self.model = FormulaBuilder.exclude_variables(
                exclude_list=exclude_list, formula=self.model, df=df
            )
        elif type(self.model) is list:
            self.model = columns_from_list(df=df, columns=self.model)
            self.model = [
                vari
                for vari in self.model
                if vari not in exclude_list and vari != self.impute_var
            ]

        #   ...and in the categoricals declared to the model (LightGBM's own,
        #       under "parameters", are checked against the data when it's fit)
        categorical_feature = self.parameters.get("categorical_feature")
        if categorical_feature:
            keep = [c for c in categorical_feature if c not in exclude_list]
            if keep != list(categorical_feature):
                self.parameters = Parameters._with_categorical_feature(
                    self.parameters, keep
                )

    #   How each model gets a predictor that's a category (as the user's list
    #       of predictors, not a formula)
    _native_categories = (ModelType.LightGBM, ModelType.XGBoost, ModelType.CatBoost)
    _needs_indicators = (
        ModelType.Regression,
        ModelType.RandomForest,
        ModelType.Multinomial,
        ModelType.OrderedCategorical,
        ModelType.SklearnModel,
        ModelType.TwoSampleRegression,
    )

    def needs_indicators(self) -> bool:
        """
        Whether text and categories have to be 0/1 columns in this model. Your
        own scikit-learn model gets them as they are if it's a Pipeline, or has
        prepare_data=, since those can have their own way to use them.
        """
        if self.modeltype != Variable.ModelType.SklearnModel:
            return self.modeltype in self._needs_indicators
        parameters = self.parameters or {}
        if parameters.get("estimator_prepare_data") is not None and not parameters.get("categorical_feature"):
            return False
        return not hasattr(parameters["estimator"](), "steps")

    def _splits_on_order(self) -> bool:
        """Trees, which can use an ordered category's place in the order."""
        if self.modeltype == Variable.ModelType.SklearnModel:
            return self.needs_indicators() and has_leaves(self.parameters["estimator"]())
        return self.modeltype in self._native_categories or (
            self.needs_indicators()
            and self.modeltype not in (Variable.ModelType.Regression, Variable.ModelType.TwoSampleRegression)
        )

    def declared_categories(self) -> list[str]:
        """categorical_feature= in its parameters (LightGBM's is with its own settings)."""
        parameters = self.parameters or {}
        nested = parameters.get("parameters")
        declared = parameters.get("categorical_feature") or (
            nested.get("categorical_feature") if isinstance(nested, dict) else None
        )
        return [declared] if isinstance(declared, str) else list(declared or [])

    def categories_as_ranks(self) -> list[str]:
        """
        The ordered categories that are numbers in this model, 0 for the lowest:
        a tree can split them at any point. A regression would fit a straight
        line, so there each one has its own coefficient.
        """
        if not isinstance(self.model, list) or not self._splits_on_order():
            return []
        other = {*self._used_as_they_are(), *self.declared_categories()}
        categories = self.categories
        return [c for c in self.model if categories.get(c) is not None and c not in other]

    def _used_as_they_are(self) -> set[str]:
        """Columns that aren't only predictors, so their values can't be changed."""
        parameters = self.parameters or {}
        used = {self.impute_var, *self.By}
        for use in ["donate_list", "donate_by"]:
            given = parameters.get(use) or []
            used.update([given] if isinstance(given, str) else given)
        return used | set(group_columns(parameters.get("group_levels")))

    def categories_as_indicators(self) -> list[str]:
        """The SRMI's categories that are 0/1 columns, one for each category, in this model."""
        if not isinstance(self.model, list) or not self.needs_indicators():
            return []
        other = {*self.categories_as_ranks(), *self.declared_categories()}
        return [c for c in self.model if c in self.categories and c not in other]

    def with_categories(self, df: IntoFrameT) -> IntoFrameT:
        """
        df with its categories the way the model needs them: categories_as_ranks()
        as numbers (-1 for a value that isn't in the list, such as no_value), and
        for LightGBM, XGBoost and CatBoost, number codes as text. (LightGBM
        numbers text itself, and wants codes from 0 without gaps.)
        """
        schema = nw.from_native(df).lazy().collect_schema()
        names = schema.names()
        changed = []
        if isinstance(self.model, list) and self.modeltype in self._native_categories:
            as_they_are = self._used_as_they_are()
            changed = [
                pl.col(c).cast(pl.String)
                for c, order in self.categories.items()
                if order is None and c in self.model and c in names and schema[c].is_numeric() and c not in as_they_are
            ]
        for c in self.categories_as_ranks():
            categories = self.categories[c]
            in_order = all(not isinstance(v, str) for v in categories) and categories == sorted(categories)
            #   (numbers in order can stay as they are)
            if c in names and not in_order:
                value = pl.col(c).cast(pl.String if isinstance(categories[0], str) else pl.Float64)
                rank = value.replace_strict(
                    categories, list(range(len(categories))), default=-1, return_dtype=pl.Float64
                )
                changed.append(pl.when(pl.col(c).is_not_null()).then(rank).alias(c))
        if not changed:
            return df
        nw_type = NarwhalsType(df)
        return nw_type.from_polars(nw_type.to_polars().with_columns(changed))

    def process_model(
        self, df: IntoFrameT, NoConstant: bool = False
    ) -> tuple[FormulaBuilder, FormulaBuilder, list[str]]:
        if type(self.model) is list:
            model_vars = self.model + [self.impute_var]

            if NoConstant:
                constant = "0"
            else:
                constant = "1"
            fb = FormulaBuilder(df=df)
            #   (NoConstant is for selecting variables)
            indicators = self.categories_as_indicators() if NoConstant else []
            terms = "+".join(f"C({c})" if c in indicators else c for c in self.model)
            fb.formula = f"{self.impute_var}~{constant}+{terms}"
            fb_rhs = FormulaBuilder(df=df)
            fb_rhs.formula = f"~{constant}+{terms}"
        else:
            if self.model == "":
                formula = "~0"
            else:
                if NoConstant:
                    formula = self.model.replace("~1", "~0")
                else:
                    formula = self.model

            fb = FormulaBuilder(df=df)
            fb.formula = f"{self.impute_var}{formula}"

            fb_rhs = FormulaBuilder(df=df)
            fb_rhs.formula = formula
            model_vars = fb.columns
        return (fb, fb_rhs, model_vars)

    def tuned_as(self) -> tuple[str, str]:
        """The variable and the model that tuned settings are for."""
        return self.step_of or (self.impute_var, "model")

    def path_tuned(self) -> str:
        """The file with its tuned settings. "" without tuning."""
        folder = self.parameters.get("tune_hyperparameter_path") or ""
        return folder and "{}/{}/{}.json".format(folder, *self.tuned_as())

    def match_targets(self, df) -> list:
        """pmm's match_on: [None], y as is, if it's not set or the variable is a yes/no."""
        from .utilities.lightgbm_wrapper import is_binary_objective

        parameters = self.parameters
        yes_no = (
            nw.from_native(df).lazy().collect_schema()[self.impute_var] == nw.Boolean
            or parameters.get("model") == Parameters.RegressionModel.Logit
            or (self.modeltype == Variable.ModelType.LightGBM and is_binary_objective(parameters.get("parameters")))
        )
        return [None] if yes_no else parameters.get("match_on") or [None]

    def check_polyagamma(self) -> None:
        """An error if it needs the optional polyagamma for its group_levels=, and it isn't installed."""
        if self.parameters and self.parameters.get("group_levels") and self.needs_polyagamma():
            fail(
                f"{self.impute_var}: a binary model with group_levels needs the "
                "optional polyagamma package - install survey-kit"
                "[polyagamma] (e.g. uv add 'survey-kit[polyagamma]').",
                error=ImportError,
            )

    def needs_polyagamma(self) -> bool:
        """
        With group_levels, a logit samples its random intercepts with
        Polya-Gamma augmentation. That's an optional dependency: True if this
        would need it, and it isn't installed.
        """
        from .utilities.lightgbm_wrapper import is_binary_objective

        parameters = self.parameters or {}
        is_logit = parameters.get("model") == Parameters.RegressionModel.Logit or (
            self.modeltype == Variable.ModelType.LightGBM and is_binary_objective(parameters.get("parameters"))
        )
        if not is_logit:
            return False
        try:
            import polyagamma  # noqa: F401
        except ImportError:
            return True
        return False

    def validate_inputs(self, df: IntoFrameT, added: list[Variable] | None = None):
        # """
        # Try to catch some variable specification errors upfront rather than
        #     finding out later that things don't work'

        # Parameters
        # ----------
        # df : IntoFrameT
        #     Input imputation data.
        # added : list[Variable] | None
        #     The variables already added to the SRMI

        # Returns
        # -------
        # None.  Throws errors if there are issues.

        # """

        self.check_polyagamma()

        #   Check for reserved variable names that will cause an error
        #       down the line and throw an error now to save time
        self._validate_reserved_names()

        #   A variable can't be both forced into the model and excluded from it
        self._validate_require_exclude_overlap()

        #   Fail before the run starts (not partway through, after some
        #       variables/iterations already succeeded) if an estimator
        #       preset's package isn't installed.
        self._validate_estimator_available(df=df)

        if isinstance(self.modeltype, own_model.Imputer):
            dtype = nw.from_native(df).lazy().collect_schema().get(self.impute_var)
            own_model.check_settings(self.modeltype, self.impute_var, self.parameters, dtype)

        #   Text can't be imputed by a model that predicts a number
        self._validate_text_needs_category_model(df=df, added=added or [])
        if self.modeltype == Variable.ModelType.OrderedCategorical and not (self.parameters or {}).get("categories"):
            fail(f"{self.impute_var}: Parameters.OrderedCategorical() needs categories=[...], from lowest to highest")

        if self.modeltype == Variable.ModelType.LightGBM:
            #   If impute_var is a dummy variable, can't run quantile gbm
            self._validate_lightgbm_boolean_quantile(df=df)

        self._validate_values_for_model(df=df, added=added or [])

        #   A bad pmm match_on entry: a typo, the log of a negative value, ...
        self._validate_match_on(df=df, added=added or [])

        if self.modeltype == Variable.ModelType.TwoSampleRegression:
            self._validate_two_sample_regression_formula()

        if (
            self.modeltype == Variable.ModelType.HotDeck
            or self.modeltype == Variable.ModelType.StatMatch
        ):
            #   If donate_vars don't have the same missingness pattern
            #       You'll be left with missing values at the end
            self._validate_hot_deck_problematic_donate_missing(df=df)

            #   Donate vars shouldn't be in model
            #       Remove them and note it
            self._validate_hot_deck_remove_donates()

    def _validate_values_for_model(self, df: IntoFrameT, added: list[Variable]) -> None:
        """
        A binary model is for 0/1's and Multinomial is for categories. (Not
        checked if the user's own steps can still change the variable.)
        """
        from .utilities.lightgbm_wrapper import is_binary_objective

        parameters = self.parameters or {}
        logit = parameters.get("model") == Parameters.RegressionModel.Logit
        lightgbm = self.modeltype == Variable.ModelType.LightGBM and is_binary_objective(parameters.get("parameters"))
        multinomial = self.modeltype == Variable.ModelType.Multinomial
        dtype = nw.from_native(df).lazy().collect_schema().get(self.impute_var)
        if not (logit or lightgbm or multinomial) or dtype is None or not dtype.is_numeric():
            return
        if self._user_steps_before(added):
            return
        try:
            values = self.df_predict_where(df, keep_vars=[self.impute_var])
        except Exception:
            #   (its Where uses a column that isn't there yet)
            return
        y = nw.col(self.impute_var)
        if multinomial:
            wrong = y != y.round(0)
        elif lightgbm and parameters["parameters"]["objective"] != "binary":
            wrong = (y < 0) | (y > 1)
        else:
            wrong = (y != 0) & (y != 1)
        found = nw.from_native(values).lazy().filter(~y.is_null()).filter(wrong).select(y).head(1).collect()
        if found.shape[0] == 0:
            return
        if multinomial:
            problem = "Multinomial is for categories. Use LightGBM, or another model for amounts"
        else:
            model = "RegressionModel.Logit" if logit else f"LightGBM's objective={parameters['parameters']['objective']!r}"
            other = "RegressionModel.OLS" if logit else "objective='regression'"
            problem = f"{model} is for a yes/no. Use {other} for an amount, or add_category() for a category"
        fail(f"{self.impute_var}: it has values such as {found.item(0, 0)}, and {problem}")

    def _validate_require_exclude_overlap(self):
        """
        A variable can't be both forced into the model (predictors_require)
        and excluded from it (predictors_exclude) - that's a contradictory
        configuration, so fail loudly here rather than silently picking one.

        Raises
        ------
        Exception
            predictors_require and predictors_exclude overlap.

        Returns
        -------
        None.

        """
        if not self.predictors.require:
            return

        overlap = set(self.predictors.require).intersection(self.predictors.exclude)
        if len(overlap):
            fail(
                f"{self.impute_var}: predictors_require and predictors_exclude "
                f"overlap on {sorted(overlap)} - a variable can't be both "
                f"required and excluded.",
                error=Exception,
            )

    def _validate_estimator_available(self, df: IntoFrameT):
        """
        If this variable declares categorical_feature (via
        Parameters.XGBoost()/CatBoost()/SklearnModel()), and model= is an
        R-style formula string, confirm any categorical_feature column
        referenced there is only ever passed through as a plain numeric
        term - catch this now, before the SRMI run starts, rather than
        mid-run.

        categorical_feature works by keeping those columns raw and casting
        them to a fixed-category dtype right before fitting. A bare
        reference to a string/categorical/enum/bool-dtype column still
        gets auto one-hot-encoded by dtype (regardless of C(...) - see
        survey_kit_formula's classify.py), which would leave no raw column
        behind for the categorical-dtype cast to apply to - so that
        combination is rejected. A numeric-dtype column stays untouched by
        the formula either way (it's a plain passthrough term), so it's
        fine for it to appear there too - _run_regression's model matrix
        already carries it through under its own name, ready for the
        categorical-dtype cast. A categorical_feature column can also
        simply be left out of the formula entirely, in which case
        _run_regression adds it into the model matrix as a plain untouched
        column alongside whatever the formula produces.

        Returns
        -------
        None.

        """
        if self.parameters is None:
            return

        categorical_feature = self.parameters.get("categorical_feature")
        if categorical_feature and type(self.model) is not list:
            formula_columns = set(FormulaBuilder.columns_from_formula(formula=self.model))
            referenced = [c for c in categorical_feature if c in formula_columns]
            if not referenced:
                return

            schema = nw.from_native(df).lazy().collect_schema()
            non_numeric_dtypes = (nw.String, nw.Categorical, nw.Enum, nw.Boolean)
            not_continuous = [
                c for c in referenced if schema[c] in non_numeric_dtypes
            ]
            if not_continuous:
                fail(
                    f"{self.impute_var}: categorical_feature columns "
                    f"{not_continuous} are referenced in model= (a formula) "
                    f"with a non-numeric dtype - a bare reference there "
                    f"still gets auto one-hot-encoded by dtype, leaving no "
                    f"raw column for categorical_feature's native-categorical "
                    f"casting to apply to. Either leave these columns out of "
                    f"the formula entirely, or pass a numeric-coded version "
                    f"of the column if it needs to appear there as a plain "
                    f"continuous term too.",
                    error=Exception,
                )

    def _user_steps_before(self, added: list[Variable]) -> bool:
        """
        Do the user's own steps, for this variable or its y/n, run before
        it's imputed? They can change it.
        """
        names = (self.impute_var, self.parent)
        steps = [
            step
            for v in [self, *(v for v in added if v.impute_var in names)]
            for step in v.transforms.pre + v.transforms.pre_initialize
        ]
        #   (two_part() and the like have steps of their own, which don't)
        return not all(
            (getattr(getattr(step, "delegate", None), "__module__", None) or "").startswith("survey_kit.")
            for step in steps
        )

    def _validate_text_needs_category_model(self, df: IntoFrameT, added: list[Variable]):
        """
        A text variable needs a model for categories (or a hot deck). The
        others predict a number, and would fail partway through the run.
        """
        if self.modeltype not in (
            Variable.ModelType.LightGBM,
            Variable.ModelType.Regression,
            Variable.ModelType.RandomForest,
            Variable.ModelType.XGBoost,
            Variable.ModelType.CatBoost,
            Variable.ModelType.SklearnModel,
            Variable.ModelType.TwoSampleRegression,
        ) or (self.parameters or {}).get("steps"):
            #   (steps= are yes/nos)
            return
        dtype = nw.from_native(df).lazy().collect_schema().get(self.impute_var)
        if dtype not in (nw.String, nw.Categorical, nw.Enum) or self._user_steps_before(added):
            return
        fail(
            f"{self.impute_var} is text ({dtype}), and {self.modeltype.name} only imputes "
            f"numbers and True/False variables. Use srmi.add_category({self.impute_var!r}), or if the "
            f"categories have an order, srmi.add_category({self.impute_var!r}, ordered=True, categories=[...]). "
            "In a Variable, use modeltype=Variable.ModelType.Multinomial or OrderedCategorical."
        )

    def _validate_match_on(self, df: IntoFrameT, added: list[Variable]):
        """
        Calculate pmm's match_on entries for the donors there are now. If
        the user's steps for the variable (or for its y/n) can still change
        it, or its Where needs a column that isn't there yet, check only
        that they can be calculated.
        """
        match_on = (self.parameters or {}).get("match_on")
        schema = nw.from_native(df).lazy().collect_schema()
        if not match_on or schema.get(self.impute_var) in (None, nw.Boolean):
            return
        check_values = not self._user_steps_before(added)
        try:
            donors = self.df_predict_where(df, keep_vars=[self.impute_var])
        except Exception:
            donors, check_values = nw.from_native(df).select(self.impute_var).to_native(), False
        donors = nw.from_native(donors).filter(~nw.col(self.impute_var).is_null()).to_native()
        try:
            for entry in range(len(match_on)):
                with_target(donors, self.impute_var, match_on, entry, check_values=check_values)
        except ValueError as e:
            logger.error(str(e))
            raise

    def _validate_two_sample_regression_formula(self):
        """
        TwoSampleRegression() saves the coefficients of columns in the data
        and of categories, not a formula's own way to code them.
        """
        if type(self.model) is list:
            return

        if "C(" in self.model:
            fail(
                f"{self.impute_var}: TwoSampleRegression's model= can't "
                f"contain C(...)/factor terms ({self.model!r}). Use a list "
                f"of predictors instead: text and the columns in "
                f"SRMI(categorical=, ordered=) are categories."
            )

    def union_required_predictors(self, formula: str) -> str:
        """
        Add any predictors_require variables not already present in formula.

        Used after variable selection (LASSO/stepwise) replaces the model
        formula, to guarantee required predictors survive selection - the
        selection methods themselves never see predictors_require (they
        don't receive the Variable object), so this has to happen here,
        in the caller, once selection has returned.

        Parameters
        ----------
        formula : str
            A model formula, typically the one returned by
            Selection.run()/lasso()/stepwise().

        Returns
        -------
        str
            formula, with any missing required predictors added.
        """
        if not self.predictors.require or formula == "":
            return formula

        fb = FormulaBuilder(formula=formula)
        existing = fb.columns_rhs
        for vari in self.predictors.require:
            if vari not in existing:
                fb.add_to_formula(vari)
        return fb.formula

    def _validate_reserved_names(self):
        """
        Check for variable anmes now that would throw an error down the line to
            avoid wasting the time before it shows up

        Raises
        ------
        Exception
            Reserved variable name used.

        Returns
        -------
        None.

        """
        reserved_names = ["Imputed"]

        full_donate = [self.impute_var]

        if "donate_list" in self.parameters.keys():
            if self.parameters["donate_list"] is not None:
                full_donate.extend(self.parameters["donate_list"])

        if len(set(full_donate).intersection(reserved_names)):
            fail(f"One of the variables to impute {full_donate} is a reserved variable in the SRMI implementation ({reserved_names})", error=Exception)

    def _validate_lightgbm_boolean_quantile(self, df: IntoFrameT):
        """
        If impute_var is a dummy variable, can't run quantile gbm

        Raises
        ------
        Exception
            No boolean dependent in quantile regression.

        Returns
        -------
        None.

        """

        impute_type = (
            nw.from_native(
                compress_df(df=nw.from_native(df).select(self.impute_var).to_native())
            )
            .lazy()
            .collect_schema()[self.impute_var]
        )

        #   Check for the passed objective
        params_lgbm = self.parameters["parameters"]

        if type(params_lgbm) is dict:
            if "objective" in params_lgbm.keys():
                if impute_type == nw.Boolean and params_lgbm["objective"] == "quantile":
                    fail(f"{self.impute_var} is boolean.  Cannot run quantile regression (objective=quantile) in LightGBM with a boolean dependent variable.", error=Exception)

    def _validate_hot_deck_remove_donates(self):
        """
        Donate vars shouldn't be in model
            Remove them and note it

        Returns
        -------
        None.

        """
        full_models = []
        for modi in self.parameters["model_list"]:
            full_models.extend(modi)
        #   Dedupe preserving order - list(set(...)) would reorder based
        #   on Python's per-process string hash randomization, breaking
        #   determinism across separate runs even with a fixed seed.
        full_models = list(dict.fromkeys(full_models))
        full_donate = [self.impute_var]
        if self.parameters["donate_list"] is not None:
            full_donate.extend(self.parameters["donate_list"])

        #   Order-preserving intersection (not set(...).intersection(...)),
        #   which would reorder based on Python's per-process string
        #   hash randomization - only used in a log message below, kept
        #   deterministic for readability/consistency.
        full_models_set = set(full_models)
        donates_in_models = [v for v in full_donate if v in full_models_set]

        if len(donates_in_models):
            logger.info(
                f"Dropping donated variables {donates_in_models} from hot deck models"
            )

            models_post = []
            for modi in self.parameters["model_list"]:
                models_post.append(
                    [itemi for itemi in modi if itemi not in donates_in_models]
                )
            logger.info(models_post)

            #   Remove any duplicates
            models_post_deduped = []
            [
                models_post_deduped.append(modi)
                for modi in models_post
                if modi not in models_post_deduped
            ]
            self.parameters["model_list"] = models_post_deduped

    def _validate_hot_deck_problematic_donate_missing(self, df: IntoFrameT):
        """
        If donate_vars don't have the same missingness pattern
            You'll be left with missing values at the end

        Parameters
        ----------
        df : IntoFrameT
            Impute dataframe.

        Raises
        ------
        Exception
            Checks for problematic missingness structure.

        Returns
        -------
        None.

        """
        #   If donate_vars don't have the same missingness pattern
        #       You'll be left with missing values at the end
        if self.parameters["donate_list"] is not None:
            additional_donates = [
                donatei
                for donatei in self.parameters["donate_list"]
                if donatei != self.impute_var
            ]

            if len(additional_donates):
                with_bad_donates = [
                    (
                        nw.col(donatei).is_null() & ~nw.col(self.impute_var).is_null()
                    ).alias(f"bad_{donatei}")
                    for donatei in additional_donates
                ]

                df_bad = nw.from_native(df).select(with_bad_donates).to_native()
                if safe_height(
                    nw.from_native(df_bad).filter(
                        #   with_bad_donates' columns are all plain
                        #       booleans (is_null()/~is_null() never
                        #       produce null themselves) - ignore_nulls
                        #       is required by newer narwhals but has no
                        #       actual effect here.
                        nw.any_horizontal(df_bad.columns, ignore_nulls=True)
                    )
                ):
                    fail(f"Cannot have missing values in donate_vars ({additional_donates} with non-missing value in '{self.impute_var}').  It will result in missings at the end of the imputation", error=Exception)

        #   Donate vars shouldn't be in model
        #       Remove them and note it
        self._validate_hot_deck_remove_donates()

    def where_impute_add_flag(self, flag: str):
        if self.sample.Where_impute is None:
            self.sample.Where_impute = nw.col(flag)
        else:
            self.sample.Where_impute = (self.sample.Where_impute) & nw.col(flag)

    def df_where(self, df: IntoFrameT, keep_vars: list | None = None) -> IntoFrameT:
        return self._df_where_list(df, [self.sample.Where], keep_vars=keep_vars)

    def df_predict_where(
        self,
        df: IntoFrameT,
        drop_imputed: bool = False,
        keep_vars: list | None = None,
    ) -> IntoFrameT:
        if drop_imputed:
            where_list = [self.sample.Where, self.sample.Where_predict, self.sample.Where_impute]
            negate_list = [False, False, True]
        else:
            where_list = [self.sample.Where, self.sample.Where_predict]
            negate_list = None

        #   The imputation_flag filter below runs after _df_where_list returns,
        #       so if we're projecting down to keep_vars inside _df_where_list,
        #       imputation_flag needs to survive that projection too.
        where_keep_vars = keep_vars
        if (
            keep_vars is not None
            and self.sample.Where_predict_only_when_not_imputed
            and self.imputation_flag != ""
            and self.imputation_flag not in keep_vars
        ):
            where_keep_vars = keep_vars + [self.imputation_flag]

        df = self._df_where_list(
            df=df,
            where_list=where_list,
            negate_list=negate_list,
            keep_vars=where_keep_vars,
        )

        if self.sample.Where_predict_only_when_not_imputed and self.imputation_flag != "":
            df = nw.from_native(df).filter(~nw.col(self.imputation_flag)).to_native()
            if where_keep_vars is not keep_vars:
                df = nw.from_native(df).select(keep_vars).to_native()
        return df

    def df_impute_where(self, df: IntoFrameT, keep_vars: list | None = None) -> IntoFrameT:
        return self._df_where_list(df, [self.sample.Where, self.sample.Where_impute], keep_vars=keep_vars)

    def df_impute_original_where(self, df: IntoFrameT) -> IntoFrameT:
        return self._df_where_list(df, [self.sample.Where, self.sample.Where_impute_original])

    def _df_where_list(
        self,
        df: IntoFrameT,
        where_list: list[str | None | nw.Expr],
        negate_list: list[bool] | None = None,
        keep_vars: list | None = None,
    ) -> IntoFrameT:
        #   Each where is a narwhals expressions (or None)
        nw_type = NarwhalsType(df)
        df = nw.from_native(df).lazy().to_native()

        where_index = 0
        for wherei in where_list:
            if wherei is not None:
                negate = False
                if negate_list is not None:
                    negate = negate_list[where_index]

                if negate:
                    df = nw.from_native(df).filter(~wherei).to_native()
                else:
                    df = nw.from_native(df).filter(wherei).to_native()

            where_index += 1

        df_lazy = nw.from_native(df).lazy()
        if keep_vars is not None:
            #   Project down to keep_vars before the single collect() below,
            #       while everything is still lazy - the filters above still
            #       see every column they need (the query optimizer pushes
            #       this projection past them), but the eventual materialized
            #       result only computes/reads keep_vars instead of every
            #       column in the input dataframe.
            df_lazy = df_lazy.select(keep_vars)

        return lazy_backend(df_lazy.collect(), nw_type).to_native()


#   ##########################################################
#   Variable.two_part() hooks - module-level (not nested closures),
#       matching the self-contained-function convention every other
#       pre/post/pre_initialize hook in this codebase already follows
#       (see tests/main/srmi.py's square_var/recalculate_interaction) -
#       column names and other per-call values ride along via
#       Variable.PrePost.Function's own `parameters=`, not a closure.
#       Only two hooks, not three - the y/n column itself is derived
#       once, directly into the returned df inside two_part() (see its
#       docstring for why), not via a pre_initialize hook.
#   ##########################################################
def _two_part_value_consistency(df, yn_var: str, value_var: str, value_if_no):
    import narwhals as nw

    #   yn_var isn't guaranteed to be boolean-dtype - a caller-given
    #       column (or an auto-built one) is just as likely to be an
    #       int-coded 0/1 flag, extremely common in raw survey data.
    #       ~nw.col(yn_var) on a non-boolean column is BITWISE NOT, not
    #       logical negation - ~1 == -2 and ~0 == -1 in two's complement,
    #       both truthy, so the "yn is false" branch below would
    #       silently match EVERY row (not just the false ones),
    #       overwriting every yn=True/value!=0 row with value_if_no.
    #       Cast to boolean explicitly so ~ means what it looks like.
    yn_bool = nw.col(yn_var).cast(nw.Boolean)
    #   A "yes" row still holding the "no" value is stale from an earlier
    #       iteration's "no" draw: null it so it's imputed. With "no"
    #       stored as missing (value_if_no None) it's already null, and
    #       every non-null value on a "yes" row is real - even 0
    if value_if_no is None:
        fixed = nw.when(~yn_bool).then(None)
    else:
        fixed = (
            nw.when(yn_bool & (nw.col(value_var) == value_if_no))
            .then(None)
            .when(~yn_bool)
            .then(value_if_no)
        )
    fixed = fixed.otherwise(nw.col(value_var)).alias(value_var)
    return nw.from_native(df).with_columns(fixed).to_native()


def _two_part_drop_yn(df, yn_var: str):
    import narwhals as nw

    return nw.from_native(df).drop(yn_var).to_native()


def missing_predictors_message(variable: Variable, missing: list[str]) -> str:
    return (
        f"{variable.impute_var}: {missing} {'are' if len(missing) > 1 else 'is'} missing for some people, and this model "
        "can't use missing values. Impute them too, fill them in, or use a model that can, such as LightGBM"
    )
