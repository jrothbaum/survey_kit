from __future__ import annotations

from copy import deepcopy
from enum import Enum
from typing import Callable

from .. import logger
from .utilities.group_sets import as_given, group_sets
from .utilities.match_targets import check_match_on


def _sklearn_forest_kwargs(parameters: dict) -> dict:
    """
    parameters for a scikit-learn forest, with n_jobs defaulting to
    Config().cpus - scikit-learn's own default (None) builds the trees
    one at a time. Read when the estimator is built, so a task launched
    with fewer cores gets its own share. The fit doesn't depend on n_jobs:
    each tree's seed is drawn before any tree is built.
    """
    if "n_jobs" in parameters:
        return parameters
    from ..orchestration.config import Config

    return {**parameters, "n_jobs": Config().cpus}


def _forest_regressor_class() -> type:
    """
    RandomForestRegressor: Intel's accelerated version when
    scikit-learn-intelex is installed (the survey-kit[sklearnex] extra),
    scikit-learn's otherwise. It's a scikit-learn subclass with everything
    imputation uses - oob_prediction_, sample_weight, apply(), max_features/
    max_samples/min_samples_leaf - several times faster. Its trees split on
    binned values, so imputations differ from scikit-learn's: the same seed
    gives the same results only with the same packages installed.
    """
    try:
        from sklearnex.ensemble import RandomForestRegressor
    except ImportError:
        from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor


def random_forest_regressor(parameters: dict):
    """A RandomForestRegressor (see _forest_regressor_class) with n_jobs defaulted."""
    return _forest_regressor_class()(**_sklearn_forest_kwargs(parameters))


#   Multinomial's defaults. Each recipient draws from one tree, so more trees
#       don't make its match any better, only slower. Bigger ones do, but the
#       memory is in proportion to the people a tree is fit to
MULTINOMIAL_TREES = 25
MULTINOMIAL_MAX_SAMPLES = 50_000


def multinomial_forest_parameters(parameters: dict, n_donors: int) -> dict:
    """parameters for Multinomial's forest, with its defaults for what isn't there."""
    #   Every predictor is tried at each split. Trying a few of them, as
    #       scikit-learn does, makes the trees different, which is for
    #       averaging them. Here each recipient uses one tree, and it's worse:
    #       in a CPS test, differences in earnings between occupations were 18%
    #       too small instead of 5%
    defaults = {"n_estimators": MULTINOMIAL_TREES, "max_features": 1.0}
    #   (scikit-learn doesn't take more than there are, or a limit without
    #       its bootstrap)
    if n_donors > MULTINOMIAL_MAX_SAMPLES and parameters.get("bootstrap", True):
        defaults["max_samples"] = MULTINOMIAL_MAX_SAMPLES
    return {**defaults, **parameters}


def _is_sklearn(model) -> bool:
    #   (a Pipeline's own steps can do anything)
    return type(model).__module__.startswith("sklearn.") and not hasattr(model, "steps")


def uses_categories(model) -> bool:
    """Whether an estimator can use a categorical column. True if we can't tell."""
    return not _is_sklearn(model) or type(model).__name__.startswith("HistGradientBoosting")


def uses_missing_values(model) -> bool:
    """Whether an estimator can be fit with missing predictors. True if we can't tell."""
    if not _is_sklearn(model):
        return True
    try:
        from sklearn.utils import get_tags
    except ImportError:
        #   (before scikit-learn 1.6)
        return model._get_tags()["allow_nan"]
    return get_tags(model).input_tags.allow_nan


def random_forest_classifier(parameters: dict):
    """
    scikit-learn's RandomForestClassifier with n_jobs defaulted. Not Intel's
    (see _forest_regressor_class): Multinomial fits the forest a few trees at a
    time, and scikit-learn's trees are the same however they're split up.
    Intel's aren't, and weren't faster for this.
    """
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(**_sklearn_forest_kwargs(parameters))


class Parameters:
    """
    Factory class for creating parameter dictionaries for different imputation methods.

    Provides static methods to generate properly formatted parameter dictionaries
    with validation and default values for each imputation approach.
    """

    #   List of acceptable input parameters
    #       Commented out if not yet implemented
    class RegressionModel(Enum):
        """
        OLS = 0
        # Probit = 1
        Logit = 2
        """

        OLS = 0
        # Probit = 1
        Logit = 2

    class ErrorDraw(Enum):
        """
        Random = 0
        pmm = 1
        leaf = 2
        """

        Random = 0
        pmm = 1
        #   Donor matching via tree leaf co-occurrence, instead of
        #       PMM's knearest-on-scalar-yhat - only for a random
        #       forest (RandomForest(), or a SklearnModel() wrapping one)
        #       that exposes per-tree leaf/node ids for a row (.apply()).
        #       Not usable with Regression() (OLS/Logit have no tree
        #       structure to match on), or with boosted trees (LightGBM()/
        #       XGBoost()/CatBoost()), where people in the same leaf aren't
        #       alike and most relationships are lost - see
        #       benchmarks/imputation/leaf-matching.md,
        #       utilities/leaf_donor_matching.py and _run_regression's
        #       "leaf" handling. Same mechanism Multinomial() already
        #       uses for its RandomForestClassifier donor pool, just
        #       generalized to any tree-ensemble mean-regression model.
        #       With group_levels, matching uses a second forest grown on
        #       the model's variables plus the group intercept (the
        #       model's own forest is fit net of the intercepts, so its
        #       leaves can't see the groups) - see _run_regression.
        leaf = 2
        #   rif_binned = 1
        #   rif_pmm = 2

    @staticmethod
    def _check_package_installed(package: str, why: str):
        """
        Fail immediately, with an actionable message, if `package` isn't
        installed - used by RandomForest/XGBoost/CatBoost so a missing
        dev-only dependency is caught the moment you configure the
        variable, not later, mid-fit, deep inside an SRMI run.
        """
        import importlib.util

        if importlib.util.find_spec(package) is None:
            message = (
                f"{why} needs the '{package}' package, which isn't "
                f"installed - it's a dev-only dependency of survey_kit "
                f"(not required for everyone, since most usage doesn't "
                f"need it). Install it with `uv add --dev {package}` (or "
                f"`pip install {package}`) first."
            )
            logger.error(message)
            raise ImportError(message)

    @staticmethod
    def _warn_dropped_parameters_pmm_keys(
        method_name: str, parameters_pmm: dict, dropped_keys: tuple[str, ...]
    ) -> None:
        """
        Warn if parameters_pmm sets any of dropped_keys to something other
        than Parameters.pmm()'s own default for that key - i.e. the caller
        actually customized a PMM parameter that method_name silently
        doesn't use (e.g. "winsor" for LightGBM(), "model" for anything
        but Regression()/RandomForest()/etc.), so it would
        otherwise have no effect with no indication why. Never warns for a
        key still sitting at pmm()'s own default - parameters_pmm usually
        just defaults to Parameters.pmm() itself, and warning on every
        untouched default would be pure noise.
        """
        pmm_defaults = Parameters.pmm()
        for keyi in dropped_keys:
            if keyi in parameters_pmm and keyi in pmm_defaults:
                if parameters_pmm[keyi] != pmm_defaults[keyi]:
                    message = (
                        f"Parameters.{method_name if '(' in method_name else method_name + '()'}: parameters_pmm sets "
                        f"{keyi}={parameters_pmm[keyi]!r}, but {method_name} "
                        f"doesn't use it - it will be ignored."
                    )
                    logger.warning(message)

    @staticmethod
    def _needs_leaves(method_name: str, error, estimator=None) -> None:
        """Raise if error=leaf is for a model without a forest to match on. estimator: a factory for yours."""
        from .utilities.leaf_donor_matching import is_boosted

        if error != Parameters.ErrorDraw.leaf:
            return
        model = None if estimator is None else estimator()
        problem = None
        if is_boosted(model):
            problem = (
                "isn't available with boosted trees. Each tree is a small correction, so people in the same leaves aren't "
                "alike, and most of the relationships between variables would be lost. Use error=ErrorDraw.pmm, or a "
                "random forest"
            )
        elif not hasattr(model, "apply"):
            problem = (
                "matches people who are in the same leaves of a forest, and is for RandomForest(), OrderedCategorical(), "
                "or a SklearnModel() with a forest (one that has .apply()). Use error=ErrorDraw.pmm"
            )
        if problem:
            message = f"Parameters.{method_name}(): error=ErrorDraw.leaf {problem}"
            logger.error(message)
            raise ValueError(message)

    @staticmethod
    def _check_match_on(method_name: str, parameters_pmm: dict | None, error, quantiles: list | None = None) -> None:
        """Raise if parameters_pmm sets match_on, but it isn't what donors are matched on."""
        if not (parameters_pmm or {}).get("match_on"):
            return
        problem = None
        if error != Parameters.ErrorDraw.pmm:
            problem = f"error={error}. It's what error=ErrorDraw.pmm matches on"
        elif quantiles:
            problem = "quantiles, which have their own way to match donors"
        if problem:
            message = f"Parameters.{method_name}(): pmm's match_on isn't available with {problem}"
            logger.error(message)
            raise ValueError(message)

    @staticmethod
    def pmm(
        knearest: int = 10,
        donate_list: list[str] = None,
        winsor: tuple[float, float] = [0, 1],
        donate_by: list[str] | str | None = None,
        match_on: list | None = None,
    ) -> dict:
        """
        Donor-matching settings for predictive mean matching, passed as
        parameters_pmm= to Parameters.Regression() (whose default error
        draw is pmm) or to LightGBM()/RandomForest()/XGBoost()/CatBoost()/
        SklearnModel(). To impute with PMM, use
        modeltype=Variable.ModelType.Regression with
        parameters=Parameters.Regression(parameters_pmm=Parameters.pmm(...)).

        Parameters
        ----------
        knearest : int, optional
            Number of nearest neighbors for matching, by default 10
        donate_list : list[str], optional
            Additional variables to impute together, by default None
            i.e., you can predict earnings amount to find a donor,
            but then also impute hours worked and weeks worked with it.
        winsor : tuple[float, float], optional
            Winsorization percentiles, by default [0, 1]
        donate_by : list[str] | str | None, optional
            Grouping variables for donation, by default None
        match_on : list, optional
            Match on the predicted means of several transformations of the
            variable, not only the variable itself. Each entry is None (the
            variable as is), a formula string, or a narwhals or polars
            expression. y in it is the variable being imputed, so the same
            setting works for several variables (its own name works too, but
            no other column). By default None, the same as [None].

            For example, [None, "log1p(y)"] predicts both earnings
            and log earnings, and matches people to donors who are close on
            both. [None, pl.col("y").log1p()] is the same. An
            entry can also be True/False ("I(y > 100000)"), to match
            on the predicted probability.

            One model is fit per entry, with the same predictors and
            settings. Each prediction is divided by its standard deviation,
            so entries count equally (two similar ones count twice), and
            what's imputed is the donor's actual value. Each entry has to be
            defined for every donor (not the log of a loss), which is
            checked when the variable is added. Not used for
            True/False variables, and not available with LightGBM()'s
            quantiles.

        Returns
        -------
        dict
            PMM parameter dictionary
        """
        match_on = check_match_on(match_on)

        if donate_by is None:
            donate_by = []
        elif type(donate_by) is str:
            donate_by = [donate_by]

        if donate_list is None:
            donate_list = []
        return deepcopy(locals())

    @staticmethod
    def LightGBM(
        tune: bool = False,
        parameters: dict | None = None,
        tuner=None,
        quantiles: list = None,
        error: Parameters.ErrorDraw = ErrorDraw.pmm,
        cv_folds: int | str = "auto",
        parameters_pmm: dict | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        group_shrinkage_k: float | None = None,
    ) -> dict:
        """
        Parameters for LightGBM-based imputation.

        Parameters
        ----------
        tune : bool, optional
            Tune the hyperparameters, by default False. Untuned, settings
            not given in `parameters` are scaled to the number of
            informative donors (lightgbm_wrapper.size_defaults): fast, and
            better than LightGBM's own defaults for small samples. With no
            `tuner`, Tuner.default() searches the settings not given in
            `parameters` (nothing left to search: no tuning). Tuning runs
            once per variable, before the SRMI run, on the observed rows.
            It's cross-validated on the loss of the models that will be
            fit (every quantile, or each of match_on's versions), with as
            many folds as cv_folds (5 without), so each tuning fit sees as
            many donors as an imputation fit. The effects of group_levels
            aren't in the tuning fits. Any test_size here is ignored.
            Results are saved in the tuner's path_save_dir, or the run's
            own folder ({path_model}/tuning) if it has none, and reused by
            later runs from that folder.
        parameters : dict | None, optional
            LightGBM model parameters, by default None. The objective is
            "binary" for a True/False column and "regression" for others,
            unless it's set here (or `quantiles` is).
        tuner : Tuner, optional
            Hyperparameter tuner - also owns whether/where tuned parameters
            get cached to disk (Tuner's own path_save_dir/overwrite, since
            the same tuner is typically reused across several variables,
            even across different modeltypes - see utilities.tuning.Tuner /
            HyperparameterSpace), by default None (Tuner.default())
        quantiles : list, optional
            Quantiles for quantile regression, by default None
        error : Parameters.ErrorDraw, optional
            How to convert yhat from LGBM into imputes.
            If pmm, draw from nearest yhat neighbors, for example.
            The default is ErrorDraw.pmm.
        cv_folds : int | str, optional
            See Parameters._tabular_ml_params's cv_folds docstring -
            same tabular-ML cv_folds mechanism RandomForest()/XGBoost()/
            CatBoost()/SklearnModel() use, by default "auto".
        parameters_pmm : dict | None, optional
            PMM parameters if using PMM error drawing, by default None.
        group_levels : list[str] | list[list[str]], optional
            Groups that each get a random intercept: a list of names for
            nested ones, from largest to smallest, or a list of lists for
            separate sets of them - see Regression()'s group_levels. LightGBM is
            fit with the current group intercepts as a fixed offset and the
            intercepts to what it leaves unexplained, alternating across the
            SRMI iterations (as for RandomForest()). With a binary objective
            ("binary"/"cross_entropy") the intercepts are on the logit scale
            and need the optional polyagamma package (survey-kit[polyagamma]).
            With quantiles, the group intercepts come from a model for the
            mean, and are a predictor in each quantile's model, so a group
            can have a different effect on each one. By default None (off).
        group_shrinkage_k : float | None, optional
            See Regression()'s group_shrinkage_k, by default None.

        Returns
        -------
        dict
            LightGBM parameter dictionary

        Raises
        ------
        Exception
            If quantiles are not between 0 and 1
        """

        if quantiles is None:
            quantiles = []

        if any([qi >= 1 for qi in quantiles]):
            message = f"LightGBM quantiles must be between 0 and 1 (passed {quantiles})"
            logger.error(message)
            raise Exception(message)

        if error == Parameters.ErrorDraw.leaf:
            from lightgbm import LGBMRegressor

            Parameters._needs_leaves("LightGBM", error, LGBMRegressor)
        group_levels = as_given(group_sets(group_levels))
        if tune and tuner is None:
            from .utilities.tuning import Tuner

            tuner = Tuner.default(fixed=list(parameters or {}))

        Parameters._check_match_on("LightGBM", parameters_pmm, error, quantiles)

        return Parameters._tabular_ml_params(
            method_name="LightGBM",
            error=error,
            #   Not a LightGBM() kwarg - lightgbm()/kit_lightgbm's own fit
            #       path never reads "random_share" (that's only consumed
            #       by _run_regression, for RandomForest/XGBoost/CatBoost/
            #       SklearnModel/OLS/Logit), so there's nothing to expose
            #       here beyond this harmless fixed placeholder value.
            random_share=1.0,
            cv_folds=cv_folds,
            parameters_pmm=parameters_pmm,
            tune=tune,
            tuner=tuner,
            extra={
                "parameters": parameters,
                "quantiles": quantiles,
                "group_levels": group_levels,
                "group_shrinkage_k": group_shrinkage_k,
            },
            reserved=("group_levels", "group_shrinkage_k"),
        )

    @staticmethod
    def HotDeck(
        model_list: list[str] | list[list[str]] = None,
        donate_list: list | None = None,
        n_hotdeck_array: int = 3,
        sequential_drop: bool = True,
    ) -> dict:
        """
        Parameters for hot HotDeck imputation

        Parameters
        ----------
        model_list : list[str] | list[list[str]]
            Each model is a list of variables that are used as match keys.
            model_list can either be a list of strings (the model itself)
            or it can be a list of lists of strings (sequential hot deck to match on)
        donate_list : list, optional
            Additional variables to impute together, by default None
            I.e., you can predict earnings amount to find a donor,
            but then also impute hours worked and weeks worked with it.
        n_hotdeck_array : int, optional
            Size of hot deck donor arrays, by default 3
        sequential_drop : bool, optional
            Drop variables sequentially until matches found, by default True
                If model_list is a list of strings (one model), should we
                sequentially drop the last variable until all recipients find
                a donor?  Makes it easier to set the hot deck/stat match up.
                Whatever recipients are STILL unmatched after every model in
                model_list (including every dropped-down level of this
                cascade) has been tried get matched fully at random instead,
                with a logged warning, rather than being left unmatched
                forever - see impute.py's hotdeck()/statmatch(), the
                guaranteed-to-succeed last resort applies regardless of
                sequential_drop or what model_list contains.

        Returns
        -------
        dict
            Hot deck parameter dictionary
        """
        #   Pending implementation (if I get to) for deterministic hot decks like the ACS
        #   sort_by:list=None):

        if donate_list is None:
            donate_list = []

        #   Placeholder if I ever want to implement an ACS-style sorted
        #       deterministic hot deck
        sort_by = None
        arguments = deepcopy(locals())

        if model_list is not None and len(model_list) > 0 and isinstance(model_list[0], str):
            #   model_list is a single model (list of variable names) - impute.py's
            #   statmatch()/hotdeck() always expect a list of models (list of lists)
            if sequential_drop:
                #   Create a list of models that sequentially drops the last item -
                #       impute.py's hotdeck()/statmatch() try each level in turn,
                #       then fall back to a fully random match (with a warning)
                #       for anyone still unmatched after the shortest level.
                seq_list = []
                for endi in range(len(model_list), 0, -1):
                    if len(model_list[0:endi]) > 0:
                        seq_list.append(model_list[0:endi])

                arguments["model_list"] = seq_list
            else:
                arguments["model_list"] = [model_list]

        #   Only shapes model_list above, at construction time - nothing
        #       downstream (hotdeck()/statmatch()) ever reads it back out
        #       of the stored parameter dict, so keeping it there would
        #       just be an inert, misleading echo of the input.
        del arguments["sequential_drop"]

        return arguments

    @staticmethod
    def StatMatch(
        model_list: list = None, donate_list: list = None, sequential_drop: bool = False
    ):
        """
        Parameters for hot statistical match imputation

        Stat match and hot deck are basically the same, but the hot deck
            iterates over the data carrying arrays of possible donor values
            whereas the stat match just does a join of donors and recipients

        Parameters
        ----------
        model_list : list[str] | list[list[str]]
            Each model is a list of variables that are used as match keys.
            model_list can either be a list of strings (the model itself)
            or it can be a list of lists of strings (sequential hot deck to match on)
        donate_list : list, optional
            Additional variables to impute together, by default None
            I.e., you can predict earnings amount to find a donor,
            but then also impute hours worked and weeks worked with it.
        sequential_drop : bool, optional
            Drop variables sequentially until matches found, by default False
                If model_list is a list of strings (one model), should we
                sequentially drop the last variable until all recipients find
                a donor?  Makes it easier to set the hot deck/stat match up.

        Returns
        -------
        dict
            stat match parameter dictionary
        """
        return Parameters.HotDeck(**locals())

    @staticmethod
    def Regression(
        model: RegressionModel = RegressionModel.OLS,
        error: ErrorDraw = ErrorDraw.pmm,
        random_share: float = 1.0,
        group_levels: list[str] | list[list[str]] | str | None = None,
        group_shrinkage_k: float | None = None,
        parameters_pmm: dict = None,
    ) -> dict:
        """
        Parameters for regression-based imputation.

        Parameters
        ----------
        model : RegressionModel, optional
            Type of regression model, by default RegressionModel.OLS
        error : ErrorDraw, optional
            Method for drawing errors, by default ErrorDraw.pmm.
            ErrorDraw.leaf isn't usable here (OLS/Logit have no tree
            structure to match donors on) - see RandomForest()/
            XGBoost()/CatBoost()/SklearnModel() for that.
            If pmm, draw from nearest yhat neighbors, for example.
            If Random, draw from observed errors for modeled observations
        random_share : float, optional
            Fraction of data to use for regression, by default 1.0
            Use less memory by running the regression on a random subset?
        group_levels : list[str] | list[list[str]], optional
            Groups that each get a random intercept.

            A list of names is NESTED groups, from LARGEST to SMALLEST:
            ["state", "county", "hhid"] is households within counties within
            states.

            A list of lists is SEPARATE sets of groups, each one nested in
            the same way, whose intercepts are estimated together and added:
            [["major_occupation", "occupation"], ["major_industry",
            "industry"]], or [["state"], ["occupation"]] if neither has
            larger groups. (["state", "occupation"] would be each state's
            own occupations.)

            The model is
            a linear mixed model for a continuous target, a logistic GLMM
            for Logit (Gibbs sampling with Polya-Gamma augmentation - needs
            the optional polyagamma package, survey-kit[polyagamma]), a
            mixed-effects-forest-style fit for
            the tree/ensemble estimators. A finer level's groups are
            nested in the coarser ones (a county id only needs to be unique
            within its state). A missing group is a group of its own. The variance of each level's intercepts is
            estimated by maximum likelihood, so how far a group's intercept
            is shrunk toward 0 depends on its size and on how large the
            group effects are relative to the residual noise. Recipients'
            intercepts are drawn from their posterior (with the variance
            components drawn too), so the
            imputations carry the uncertainty in the group effects; a
            recipient in a group with no donors gets a draw from the group
            effect distribution. See Impute._fit_group_intercepts. By
            default None (off).
        group_shrinkage_k : float | None, optional
            None (default): estimate each level's intercept variance.
            A number k: hold each level's variance at residual variance / k
            instead (an unweighted group of n rows is then shrunk by
            n / (n + k)) - for when there are too few groups to estimate
            it. Only meaningful when group_levels is set.
        parameters_pmm : dict, optional
            PMM parameters if using PMM error drawing, by default None

        Returns
        -------
        dict
            Regression parameter dictionary
        """
        group_levels = as_given(group_sets(group_levels))

        Parameters._needs_leaves("Regression", error)

        params = deepcopy(locals())
        if parameters_pmm is None:
            #   leaf needs donate_list/donate_by too (same shape as pmm's
            #       dict, just ignoring knearest/winsor) - see
            #       _tabular_ml_params's identical grouping below.
            if error in (Parameters.ErrorDraw.pmm, Parameters.ErrorDraw.leaf):
                parameters_pmm = Parameters.pmm()
            else:
                parameters_pmm = {}
        Parameters._check_match_on("Regression", parameters_pmm, error)

        for keyi, valuei in parameters_pmm.items():
            if keyi != "model":
                params[keyi] = valuei

        del params["parameters_pmm"]
        return params

    @staticmethod
    def _categorical_enum_dtypes(
        categorical_feature: list[str], *dfs: object
    ) -> dict[str, object]:
        """
        Build {column: pl.Enum(categories)} for categorical_feature's
        columns, categories being the sorted union of unique values across
        every frame in dfs - one frame or several (e.g.
        _categorical_enum_prepare_data below, where the donor pool and
        recipients need the SAME category set or the same column could end
        up with mismatched Enum dtypes between them) both work the same
        way. This is the dtype XGBoost/CatBoost's sklearn APIs actually
        need for native categorical handling.

        Categories are the values as text (an Enum's have to be), without
        nulls - cast numeric codes to String before the Enum.
        """
        import polars as pl

        dtypes = {}
        for coli in categorical_feature:
            #   Not in this fit (left out of the first iteration, say)
            if any(coli not in dfi.columns for dfi in dfs):
                continue
            categories = set()
            for dfi in dfs:
                categories |= set(
                    dfi[coli].cast(pl.String).drop_nulls().unique().to_list()
                )
            dtypes[coli] = pl.Enum(sorted(categories))
        return dtypes

    @staticmethod
    def _categorical_enum_prepare_data(
        categorical_feature: list[str],
    ) -> Callable[[object, object], tuple[object, object]]:
        """
        Build a prepare_data(df_model, df_impute) hook that casts
        categorical_feature's columns to a shared, fixed-category dtype
        (polars Enum) in both frames - see _categorical_enum_dtypes.
        """

        def _prepare_data(df_model, df_impute):
            import polars as pl

            dtypes = Parameters._categorical_enum_dtypes(
                categorical_feature, df_model, df_impute
            )
            for coli, enum_dtype in dtypes.items():
                as_enum = pl.col(coli).cast(pl.String).cast(enum_dtype)
                df_model = df_model.with_columns(as_enum)
                df_impute = df_impute.with_columns(as_enum)
            return df_model, df_impute

        return _prepare_data

    @staticmethod
    def _with_categorical_feature(
        parameters: dict, categorical_feature: list[str]
    ) -> dict:
        """
        A copy of parameters with a different categorical_feature. Setting
        parameters["categorical_feature"] alone isn't enough for
        XGBoost()/CatBoost(): their estimator is built with the list too.
        """
        parameters = {**parameters, "categorical_feature": categorical_feature}
        estimator = parameters.get("estimator")
        if isinstance(estimator, _CategoricalEstimator):
            estimator = estimator.with_categorical_feature(categorical_feature)
            parameters["estimator"] = estimator
            parameters["estimator_prepare_data"] = estimator.prepare_data
        return parameters

    @staticmethod
    def _tabular_ml_params(
        method_name: str,
        error: ErrorDraw,
        random_share: float,
        cv_folds: int | str,
        parameters_pmm: dict | None,
        extra: dict | None = None,
        reserved: tuple[str, ...] = (),
        tune: bool = False,
        tuner=None,
    ) -> dict:
        """
        Shared parameter-dict assembly for every tabular-ML imputation
        method - LightGBM()/RandomForest()/XGBoost()/CatBoost()/
        SklearnModel() all route their error/random_share/cv_folds/
        parameters_pmm/tune/tuner handling through here, so cv_folds (and
        the tune-before-run mechanism) is one consistently-named,
        consistently-behaved kwarg across all five instead of each function
        reinventing it.

        tune/tuner : see utilities.tuning.Tuner. Also derives
        "tune_overwrite"/"tune_hyperparameter_path" from tuner's own
        overwrite/path_save_dir (rather than exposing them as separate
        XXX() kwargs) - the same tuner is typically reused across several
        variables (even across different modeltypes), so this stays
        consistent automatically instead of needing to be repeated on
        every single Parameters.XXX() call. `tune` is forced to False if
        `tuner` is None (can't tune without a tuner).

        cv_folds is deliberately scoped to these tabular-ML methods only -
        Parameters.Regression() (plain OLS/Logit) doesn't expose it at
        all, since "refit on folds to correct in-sample bias" isn't a
        meaningful notion for a fixed-form parametric regression the way
        it is for these more flexible, potentially-overfit models.

        Parameters
        ----------
        method_name : str
            Name of the calling Parameters.XXX() function, for warning
            messages when a dropped parameters_pmm key was actually
            customized (see _warn_dropped_parameters_pmm_keys).
        error : ErrorDraw
            Method for drawing errors - see Regression()'s error
            docstring.
        random_share : float
            Fraction of data to use for fitting.
        cv_folds : int | str
            If > 1, PMM matches on cross-fitted predictions (___prediction
            / ___yhat): donors are split into cv_folds folds and a model
            is fit without each one. Each donor is predicted by the model
            that never saw it, and each recipient by one fold model drawn
            at random, so both sides come from the same kind of model. A
            model's in-sample predictions on its own training data are
            systematically closer to the truth than its predictions for
            new rows, which narrows PMM's donor set: each recipient gets
            roughly its own predicted mean (in a masked CPS test, too few
            small and too many upper-middle amounts). Costs cv_folds model
            fits (LightGBM; the other learners also keep the fit on all
            donors, for coefficients/importances, leaf matching and group
            effects). "auto" (LightGBM's default): 3 folds for a model with
            at least 5,000 informative donors (nonzero values; for a y/n,
            the rarer answer), otherwise 5 (see cross_fit.fold_count).
            Otherwise 5 by default (RandomForest: 0, as its out-of-bag
            predictions do the same for donors); 0 uses the in-sample
            fit. Caveat: an earlier CPS earnings benchmark found the
            noisier fold predictions pull imputations toward the
            respondents under MAR, which a random-mask test can't show.
        parameters_pmm : dict | None
            PMM parameters if using PMM error drawing - defaults to
            Parameters.pmm() when error is pmm.
        extra : dict | None, optional
            Caller-specific keys (e.g. "estimator"/"categorical_feature"
            for the sklearn-style models, "parameters"/"quantiles" for
            LightGBM) merged into the result alongside
            error/random_share/cv_folds/tune/tuner, by default None.
        reserved : tuple[str, ...], optional
            Extra parameters_pmm keys to exclude from the merge, beyond
            "model"/"error"/"random_share"/"cv_folds" (always excluded) -
            e.g. the sklearn-style models also reserve
            "estimator"/"categorical_feature"/"estimator_prepare_data". By
            default ().

        Returns
        -------
        dict
            Assembled parameter dictionary.
        """
        if parameters_pmm is None:
            #   leaf (RandomForest()/XGBoost()/CatBoost()/SklearnModel()
            #       only - see ErrorDraw.leaf's docstring) still needs
            #       donate_list/donate_by from pmm()'s dict, even though
            #       it ignores knearest/winsor - same parameters_pmm shape
            #       as pmm itself, so it's simplest to default it the
            #       same way here rather than inventing a second default.
            parameters_pmm = (
                Parameters.pmm()
                if error in (Parameters.ErrorDraw.pmm, Parameters.ErrorDraw.leaf)
                else {}
            )

        Parameters._check_match_on(method_name, parameters_pmm, error)
        if error == Parameters.ErrorDraw.leaf:
            Parameters._warn_dropped_parameters_pmm_keys(f"{method_name}(error=ErrorDraw.leaf)", parameters_pmm, ("knearest",))

        if tuner is None:
            #   Can't tune without a tuner!
            tune = False

        params = {
            "error": error,
            "random_share": random_share,
            "cv_folds": cv_folds,
            "tune": tune,
            "tuner": tuner,
            "tune_overwrite": tuner.overwrite if tuner is not None else False,
            "tune_hyperparameter_path": (
                tuner.path_save_dir if tuner is not None else ""
            ),
        }
        if extra:
            params.update(extra)

        always_reserved = ("model", "error", "random_share", "cv_folds")
        Parameters._warn_dropped_parameters_pmm_keys(
            method_name, parameters_pmm, always_reserved + reserved
        )

        for keyi, valuei in parameters_pmm.items():
            if keyi not in always_reserved and keyi not in reserved:
                params[keyi] = valuei

        return params

    @staticmethod
    def _sklearn_model_params(
        method_name: str,
        model_factory: Callable[[], object],
        error: ErrorDraw,
        random_share: float,
        cv_folds: int,
        categorical_feature: list[str] | str | None,
        parameters_pmm: dict | None,
        prepare_data: Callable[[object, object], tuple[object, object]] | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        group_shrinkage_k: float | None = None,
        tune: bool = False,
        tuner=None,
    ) -> dict:
        """
        Shared parameter-dict assembly for RandomForest()/XGBoost()/
        CatBoost()/SklearnModel() - all four just plug a different
        model_factory (and, where relevant, categorical_feature/
        prepare_data) into the same underlying machinery _run_regression
        already provides for OLS/Logit (formula/model-matrix handling,
        PMM donor matching, cv_folds, error draws, group_levels). This is
        the sklearn-style-only counterpart of Regression()'s own
        group_levels/group_shrinkage_k - see Regression()'s docstring for
        what they do (LightGBM() has its own, handled in its own fit
        path). prepare_data, if any, is owned entirely by the
        model choice itself - _run_regression just calls it, generically,
        without knowing what it does.

        tune/tuner : see _tabular_ml_params - SRMI runs a Tuner.run_estimator()
        pass (using model_factory() as the template estimator) before the
        SRMI run starts, the same way it does for LightGBM's tune=True.
        """
        if categorical_feature is None:
            categorical_feature = []
        elif type(categorical_feature) is str:
            categorical_feature = [categorical_feature]

        group_levels = as_given(group_sets(group_levels))

        return Parameters._tabular_ml_params(
            method_name=method_name,
            error=error,
            random_share=random_share,
            cv_folds=cv_folds,
            parameters_pmm=parameters_pmm,
            tune=tune,
            tuner=tuner,
            extra={
                "estimator": model_factory,
                "categorical_feature": categorical_feature,
                "estimator_prepare_data": prepare_data,
                "group_levels": group_levels,
                "group_shrinkage_k": group_shrinkage_k,
            },
            reserved=(
                "estimator",
                "categorical_feature",
                "estimator_prepare_data",
                "group_levels",
                "group_shrinkage_k",
            ),
        )

    @staticmethod
    def _random_forest_defaults(parameters: dict) -> dict:
        """RandomForest()'s defaults (see its docstring) - anything passed wins."""
        defaults = {"max_features": 1 / 3, "min_samples_leaf": 5}
        if parameters.get("bootstrap", True):
            defaults["max_samples"] = 0.5
        parameters = {**defaults, **parameters}
        if parameters.get("bootstrap", True) and "oob_score" not in parameters:
            #   Out-of-bag predictions are the donors' honest matching
            #       values (see oob_score in RandomForest()'s docstring)
            parameters = {**parameters, "oob_score": True}
        return parameters

    @staticmethod
    def RandomForest(
        parameters: dict | None = None,
        error: ErrorDraw = ErrorDraw.pmm,
        random_share: float = 1.0,
        cv_folds: int = 0,
        group_levels: list[str] | list[list[str]] | str | None = None,
        group_shrinkage_k: float | None = None,
        parameters_pmm: dict = None,
        tune: bool = False,
        tuner=None,
    ) -> dict:
        """
        Parameters for RandomForestRegressor-based imputation (mean
        regression only - scikit-learn's RandomForestRegressor has no
        native quantile-loss support). No native categorical handling
        either: as for OLS/Logit, text predictors are one-hot encoded, and
        a category stored as a number needs a "~...+C(var)+..." formula.

        Parameters
        ----------
        parameters : dict, optional
            Keyword arguments passed straight through to
            sklearn.ensemble.RandomForestRegressor(**parameters) - or
            scikit-learn-intelex's accelerated version when the
            survey-kit[sklearnex] extra is installed (see
            _forest_regressor_class) - by default None (RandomForestRegressor's
            own defaults, plus oob_score=True, with n_jobs defaulting to
            Config().cpus). oob_score=True (the default whenever
            bootstrap isn't False) makes the donors' PMM matching values
            their out-of-bag predictions: each donor is predicted only
            by trees that never saw it, just as recipients are. The
            in-sample fit of fully grown trees nearly reproduces each
            donor's own y, so matching recipients' (out-of-sample)
            predictions against it draws donors from the middle of the
            conditional distribution - in a CPS earnings benchmark this
            pushed the imputed median up ~10-15%. It costs nothing
            extra (unlike cv_folds, which takes precedence when set).
            Pass oob_score=False to match on the in-sample fit instead.

            Unless passed, three settings differ from scikit-learn's own
            defaults: max_features=1/3 (a third of the predictors tried
            at each split - Breiman's regression default; scikit-learn's
            1.0 tries all of them, which makes it bagged trees, not a
            random forest), max_samples=0.5 (each tree sees half the
            rows; only with bootstrap) and min_samples_leaf=5. In the CPS
            work benchmark, together they were 2-3x faster, with better
            means and shares (part-year earnings +23% vs +33%, simple-
            statistic coverage 0.95 vs 0.91) and a weaker log-hours
            coefficient (-7% vs -3.5%) - pass parameters to override any
            of them.
        error : ErrorDraw, optional
            Method for drawing errors - see Regression()'s error
            docstring, by default ErrorDraw.pmm. ErrorDraw.leaf is also
            available here (unlike Regression()) - donates by leaf
            co-occurrence in the fitted tree ensemble instead of
            PMM's knearest-on-scalar-yhat, the same mechanism
            Multinomial() uses for its RandomForestClassifier donor
            pool.
        random_share : float, optional
            Fraction of data to use for fitting, by default 1.0.
        cv_folds : int, optional
            See Parameters._tabular_ml_params's cv_folds docstring, by default 0:
            out-of-bag predictions (oob_score, on by default) already give
            donors honest predictions without refitting; cv_folds > 1
            takes precedence over them.
        group_levels : list[str] | list[list[str]], optional
            Groups with an effect of their own. A list of names is nested, and
            a list of lists is separate sets of groups - see Regression()'s
            group_levels docstring, by default None (off).
        group_shrinkage_k : float, optional
            See Regression()'s group_shrinkage_k docstring, by default None.
        parameters_pmm : dict, optional
            PMM parameters if using PMM error drawing, by default None.
        tune : bool, optional
            Whether to tune hyperparameters for this run, by default False.
            No effect if `tuner` is None. See utilities.tuning.Tuner -
            SRMI runs a Tuner.run_estimator() pass (over `tuner`'s own
            HyperparameterSpace, against RandomForestRegressor(**parameters)
            as the template estimator) before the SRMI run starts.
        tuner : Tuner, optional
            Hyperparameter tuner - also owns whether/where tuned parameters
            get cached to disk (Tuner's own path_save_dir/overwrite, since
            the same tuner is typically reused across several variables,
            even across different modeltypes), by default None.

        Returns
        -------
        dict
            RandomForest parameter dictionary
        """
        if parameters is None:
            parameters = {}
        parameters = Parameters._random_forest_defaults(parameters)

        def _factory():
            return random_forest_regressor(parameters)

        return Parameters._sklearn_model_params(
            method_name="RandomForest",
            model_factory=_factory,
            error=error,
            random_share=random_share,
            cv_folds=cv_folds,
            categorical_feature=None,
            parameters_pmm=parameters_pmm,
            group_levels=group_levels,
            group_shrinkage_k=group_shrinkage_k,
            tune=tune,
            tuner=tuner,
        )

    @staticmethod
    def XGBoost(
        parameters: dict | None = None,
        error: ErrorDraw = ErrorDraw.pmm,
        random_share: float = 1.0,
        cv_folds: int = 5,
        categorical_feature: list[str] | str | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        group_shrinkage_k: float | None = None,
        parameters_pmm: dict = None,
        tune: bool = False,
        tuner=None,
    ) -> dict:
        """
        Parameters for XGBoost-based imputation (mean regression only -
        see Parameters._tabular_ml_params's cv_folds docstring for why an
        honest donor-pool prediction matters more for flexible models
        like this one).

        Parameters
        ----------
        parameters : dict, optional
            Keyword arguments passed straight through to
            xgboost.XGBRegressor(**parameters), on top of
            learning_rate=0.1, n_estimators=100, max_depth=6,
            min_child_weight=20 (each overridable here). Those defaults
            match LightGBM's regularization rather than XGBRegressor's
            own (learning_rate=0.3, min_child_weight=1): pmm matches
            donors on their in-sample predictions, and a loosely
            regularized fit nearly reproduces each donor's own y, so
            imputations come from the middle of each conditional
            distribution - in a CPS earnings benchmark XGBRegressor's own
            defaults pushed imputed earnings up 4-10%, these about as
            much as LightGBM (cv_folds, on by default, is the other
            remedy - see its caveat).
        error : ErrorDraw, optional
            Method for drawing errors - see Regression()'s error
            docstring, by default ErrorDraw.pmm. ErrorDraw.leaf isn't
            available: people in the same leaf of a boosted tree aren't
            alike.
        random_share : float, optional
            Fraction of data to use for fitting, by default 1.0.
        cv_folds : int, optional
            See Parameters._tabular_ml_params's cv_folds docstring, by default 5.
        categorical_feature : list[str] | str | None, optional
            Predictor column names to treat as native categoricals
            (XGBoost's own histogram-based categorical splits, not
            one-hot encoding). Works with either form of the Variable's
            `model=` - a plain column list, or an R-style formula string
            as long as these columns are either left out of the formula
            entirely or referenced there only as a plain numeric term
            (see Variable._validate_estimator_available) - a bare
            reference to a non-numeric-dtype column in the formula still
            gets auto one-hot-encoded there regardless of this setting,
            which is what that validation catches. By default None (no
            native categoricals).
        group_levels : list[str] | list[list[str]], optional
            Groups with an effect of their own. A list of names is nested, and
            a list of lists is separate sets of groups - see Regression()'s
            group_levels docstring, by default None (off).
        group_shrinkage_k : float, optional
            See Regression()'s group_shrinkage_k docstring, by default None.
        parameters_pmm : dict, optional
            PMM parameters if using PMM error drawing, by default None.
        tune : bool, optional
            Whether to tune hyperparameters for this run, by default False.
            No effect if `tuner` is None. See utilities.tuning.Tuner -
            SRMI runs a Tuner.run_estimator() pass (over `tuner`'s own
            HyperparameterSpace, against the constructed XGBRegressor as
            the template estimator) before the SRMI run starts.
        tuner : Tuner, optional
            Hyperparameter tuner - also owns whether/where tuned parameters
            get cached to disk (Tuner's own path_save_dir/overwrite, since
            the same tuner is typically reused across several variables,
            even across different modeltypes), by default None.

        Returns
        -------
        dict
            XGBoost parameter dictionary
        """
        Parameters._check_package_installed("xgboost", "Parameters.XGBoost()")

        if categorical_feature is None:
            cat_list = []
        elif type(categorical_feature) is str:
            cat_list = [categorical_feature]
        else:
            cat_list = list(categorical_feature)

        parameters = {
            "learning_rate": 0.1,
            "n_estimators": 100,
            "max_depth": 6,
            "min_child_weight": 20,
            **(parameters or {}),
        }

        factory = _XGBoostEstimator(parameters, cat_list)
        Parameters._needs_leaves("XGBoost", error, factory)

        return Parameters._sklearn_model_params(
            method_name="XGBoost",
            model_factory=factory,
            error=error,
            random_share=random_share,
            cv_folds=cv_folds,
            categorical_feature=categorical_feature,
            parameters_pmm=parameters_pmm,
            prepare_data=factory.prepare_data,
            group_levels=group_levels,
            group_shrinkage_k=group_shrinkage_k,
            tune=tune,
            tuner=tuner,
        )

    @staticmethod
    def CatBoost(
        parameters: dict | None = None,
        error: ErrorDraw = ErrorDraw.pmm,
        random_share: float = 1.0,
        cv_folds: int = 5,
        categorical_feature: list[str] | str | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        group_shrinkage_k: float | None = None,
        parameters_pmm: dict = None,
        tune: bool = False,
        tuner=None,
    ) -> dict:
        """
        Parameters for CatBoost-based imputation (mean regression only).

        Parameters
        ----------
        parameters : dict, optional
            Keyword arguments passed straight through to
            catboost.CatBoostRegressor(**parameters), on top of
            verbose=0, learning_rate=0.1, iterations=100, depth=6 (each
            but verbose overridable here) - LightGBM-like regularization
            rather than CatBoostRegressor's own 1,000 iterations, for the
            same reason as XGBoost()'s defaults (see its parameters
            docstring: in a CPS earnings benchmark CatBoostRegressor's
            own defaults pushed imputed earnings up 2-6%).
        error : ErrorDraw, optional
            Method for drawing errors - see Regression()'s error
            docstring, by default ErrorDraw.pmm. ErrorDraw.leaf isn't
            available: people in the same leaf of a boosted tree aren't
            alike.
        random_share : float, optional
            Fraction of data to use for fitting, by default 1.0.
        cv_folds : int, optional
            See Parameters._tabular_ml_params's cv_folds docstring, by default 5.
        categorical_feature : list[str] | str | None, optional
            Predictor column names to treat as native categoricals
            (CatBoost's own ordered-target-statistic categorical
            handling, not one-hot encoding) - see XGBoost()'s
            categorical_feature docstring for why this is separate from a
            formula's C(...) syntax. By default None (no native
            categoricals).
        group_levels : list[str] | list[list[str]], optional
            Groups with an effect of their own. A list of names is nested, and
            a list of lists is separate sets of groups - see Regression()'s
            group_levels docstring, by default None (off).
        group_shrinkage_k : float, optional
            See Regression()'s group_shrinkage_k docstring, by default None.
        parameters_pmm : dict, optional
            PMM parameters if using PMM error drawing, by default None.
        tune : bool, optional
            Whether to tune hyperparameters for this run, by default False.
            No effect if `tuner` is None. See utilities.tuning.Tuner -
            SRMI runs a Tuner.run_estimator() pass (over `tuner`'s own
            HyperparameterSpace, against the constructed CatBoostRegressor
            as the template estimator) before the SRMI run starts.
        tuner : Tuner, optional
            Hyperparameter tuner - also owns whether/where tuned parameters
            get cached to disk (Tuner's own path_save_dir/overwrite, since
            the same tuner is typically reused across several variables,
            even across different modeltypes), by default None.

        Returns
        -------
        dict
            CatBoost parameter dictionary
        """
        Parameters._check_package_installed("catboost", "Parameters.CatBoost()")

        if categorical_feature is None:
            cat_features_list = []
        elif type(categorical_feature) is str:
            cat_features_list = [categorical_feature]
        else:
            cat_features_list = list(categorical_feature)

        parameters = {
            "learning_rate": 0.1,
            "iterations": 100,
            "depth": 6,
            **(parameters or {}),
        }

        factory = _CatBoostEstimator(parameters, cat_features_list)
        Parameters._needs_leaves("CatBoost", error, factory)

        return Parameters._sklearn_model_params(
            method_name="CatBoost",
            model_factory=factory,
            error=error,
            random_share=random_share,
            cv_folds=cv_folds,
            categorical_feature=categorical_feature,
            parameters_pmm=parameters_pmm,
            prepare_data=factory.prepare_data,
            group_levels=group_levels,
            group_shrinkage_k=group_shrinkage_k,
            tune=tune,
            tuner=tuner,
        )

    @staticmethod
    def SklearnModel(
        factory: Callable[[], object],
        error: ErrorDraw = ErrorDraw.pmm,
        random_share: float = 1.0,
        cv_folds: int = 5,
        categorical_feature: list[str] | str | None = None,
        prepare_data: Callable[[object, object], tuple[object, object]] | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        group_shrinkage_k: float | None = None,
        parameters_pmm: dict = None,
        tune: bool = False,
        tuner=None,
    ) -> dict:
        """
        Parameters for imputation using any sklearn-compatible estimator
        you bring yourself (mean regression only) - the escape hatch for
        anything without a dedicated RandomForest()/XGBoost()/CatBoost()
        function.

        Parameters
        ----------
        factory : Callable[[], object]
            Zero-arg callable returning a fresh, unfitted
            sklearn-compatible estimator (supporting .fit(X, y) and
            .predict(X), plus .fit(..., sample_weight=...) if you're using
            a weight variable). E.g. `lambda: MyModel(some_hyperparam=5)`.
        error : ErrorDraw, optional
            Method for drawing errors - see Regression()'s error
            docstring, by default ErrorDraw.pmm. ErrorDraw.leaf is also
            available here (unlike Regression()) - donates by leaf
            co-occurrence in the fitted tree ensemble instead of
            PMM's knearest-on-scalar-yhat, the same mechanism
            Multinomial() uses for its RandomForestClassifier donor
            pool. Requires a random forest with .apply(), not boosted trees.
        random_share : float, optional
            Fraction of data to use for fitting, by default 1.0.
        cv_folds : int, optional
            See Parameters._tabular_ml_params's cv_folds docstring, by default 5.
        categorical_feature : list[str] | str | None, optional
            Predictor column names to cast to a fixed-category dtype
            (polars Enum) in the model matrix before fitting - useful if
            your own estimator wants that dtype for native categorical
            handling, the same way XGBoost/CatBoost do. This only casts
            the dtype; if your model needs the categorical columns
            communicated some other way too (e.g. a constructor kwarg
            naming them), use `prepare_data` instead/as well. By default
            None.
        prepare_data : Callable[[df_model, df_impute], (df_model, df_impute)], optional
            Full control over preparing the model matrix right before
            fitting/predicting - called once, on both the donor pool and
            recipient frames together (so anything derived from both, like
            fixed Enum categories, stays consistent between them), after
            the regular formula/model-matrix construction and before your
            factory's model is fit. By default None (no extra prep beyond
            categorical_feature, if any).
        group_levels : list[str] | list[list[str]], optional
            Groups with an effect of their own. A list of names is nested, and
            a list of lists is separate sets of groups - see Regression()'s
            group_levels docstring, by default None (off).
        group_shrinkage_k : float, optional
            See Regression()'s group_shrinkage_k docstring, by default None.
        parameters_pmm : dict, optional
            PMM parameters if using PMM error drawing, by default None.
        tune : bool, optional
            Whether to tune hyperparameters for this run, by default False.
            No effect if `tuner` is None. See utilities.tuning.Tuner - SRMI
            runs a Tuner.run_estimator() pass (over `tuner`'s own
            HyperparameterSpace, against factory() as the template
            estimator) before the SRMI run starts. Your estimator needs a
            real sklearn .set_params()/.get_params() (true of anything
            built on sklearn.base.BaseEstimator) for the tuned
            hyperparameters to actually apply.
        tuner : Tuner, optional
            Hyperparameter tuner - also owns whether/where tuned parameters
            get cached to disk (Tuner's own path_save_dir/overwrite, since
            the same tuner is typically reused across several variables,
            even across different modeltypes), by default None.

        Returns
        -------
        dict
            Custom sklearn-model parameter dictionary
        """
        if categorical_feature and prepare_data is None and not uses_categories(factory()):
            message = (
                f"Parameters.SklearnModel(): {type(factory()).__name__} doesn't use categories itself, so it can't use "
                "categorical_feature=. Leave it out. Text, and categories in SRMI(categorical=, ordered=), become numbers "
                "in its model"
            )
            logger.error(message)
            raise ValueError(message)
        if categorical_feature:
            cat_list = (
                [categorical_feature]
                if type(categorical_feature) is str
                else list(categorical_feature)
            )
            categorical_prep = Parameters._categorical_enum_prepare_data(cat_list)
            if prepare_data is not None:
                user_prep = prepare_data

                def _combined_prepare_data(df_model, df_impute):
                    df_model, df_impute = categorical_prep(df_model, df_impute)
                    return user_prep(df_model, df_impute)

                prepare_data = _combined_prepare_data
            else:
                prepare_data = categorical_prep

        Parameters._needs_leaves("SklearnModel", error, factory)

        return Parameters._sklearn_model_params(
            method_name="SklearnModel",
            model_factory=factory,
            error=error,
            random_share=random_share,
            cv_folds=cv_folds,
            categorical_feature=categorical_feature,
            parameters_pmm=parameters_pmm,
            prepare_data=prepare_data,
            group_levels=group_levels,
            group_shrinkage_k=group_shrinkage_k,
            tune=tune,
            tuner=tuner,
        )

    @staticmethod
    def Imputer(
        error: ErrorDraw = ErrorDraw.pmm,
        random_share: float = 1.0,
        cv_folds: int = 5,
        parameters_pmm: dict | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        group_shrinkage_k: float | None = None,
    ) -> dict:
        """
        Parameters for a model of your own (SRMI.Imputer) that returns
        predictions: how SRMI chooses the imputed value from them. A model that
        returns draws has already chosen, and has no parameters.

        Parameters
        ----------
        error : ErrorDraw, optional
            pmm (the default) uses the answer of someone with a similar
            prediction. Random uses the prediction plus a random error. For a
            True/False variable, it's True with the predicted probability.
        random_share : float, optional
            Share of the people who answered to fit the model to, by default 1.0.
        cv_folds : int, optional
            The people who answered are predicted by models that weren't fit to
            them, from this many groups, by default 5. That's as many more fits.
            0 turns it off.
        parameters_pmm : dict, optional
            Matching settings, from Parameters.pmm(), by default None.
        group_levels : list[str] | list[list[str]], optional
            Groups with an effect of their own, added to your model's
            predictions. A list of names is nested, and a list of lists is
            separate sets of groups - see Regression()'s group_levels, by
            default None. Keep cv_folds on: with 0, a model that fits its own
            data closely leaves nothing for the groups.
        group_shrinkage_k : float, optional
            See Regression()'s group_shrinkage_k, by default None.

        Returns
        -------
        dict
            For parameters=, with modeltype= your model.
        """
        return Parameters._sklearn_model_params(
            method_name="Imputer",
            model_factory=None,
            error=error,
            random_share=random_share,
            cv_folds=cv_folds,
            categorical_feature=None,
            parameters_pmm=parameters_pmm,
            group_levels=group_levels,
            group_shrinkage_k=group_shrinkage_k,
        )

    @staticmethod
    def _category_steps(steps: list | None, split_within: bool) -> dict:
        """steps= and split_within= of Multinomial() and OrderedCategorical()."""
        if steps is None and not split_within:
            return {}
        if not steps:
            raise ValueError("split_within=True needs steps=[...]" if steps is None else "steps= is empty")
        return {"steps": list(steps) if isinstance(steps, (list, tuple)) else [steps], "split_within": split_within}

    @staticmethod
    def _category_groups(group_levels: list[str] | list[list[str]] | str | None) -> dict:
        """group_levels= of Multinomial() and OrderedCategorical()."""
        if not group_levels:
            return {}
        return {"group_levels": as_given(group_sets(group_levels))}

    @staticmethod
    def Multinomial(
        parameters: dict | None = None,
        donate_list: list[str] | None = None,
        donate_by: list[str] | str | None = None,
        random_share: float = 1.0,
        steps: list | None = None,
        split_within: bool = False,
        group_levels: list[str] | list[list[str]] | str | None = None,
    ) -> dict:
        """
        Parameters for imputing an unordered categorical variable with 3+
        levels: a hot deck where the cells are the leaves of a
        RandomForestClassifier's trees. Each recipient gets one tree, chosen
        at random, and a donor from its leaf in that tree, drawn in
        proportion to the weight (the bootstrap's or the survey's, if there
        is one). That's a draw from the forest's predicted probabilities.
        The trees are fit a few at a time and not kept, so hundreds of
        categories don't need the memory of the whole forest. See
        imputation/utilities/leaf_donor_matching.RandomTreeHotDeck.

        This is a distinct imputation shape from
        RandomForest()/XGBoost()/CatBoost()/SklearnModel() above - those
        are all mean regression (a single continuous yhat, optionally
        PMM-matched); this is genuinely multi-class classification, with
        the donor match itself driven by which trees group two rows
        together, not by distance on a predicted scalar. There's no
        error=/cv_folds= here for that reason - PMM-style matching on a
        scalar prediction and "refit on folds to correct in-sample bias"
        both assume a scalar yhat, which doesn't exist for this method.

        Parameters
        ----------
        parameters : dict, optional
            Keyword arguments passed straight through to
            sklearn.ensemble.RandomForestClassifier(**parameters), by
            default None: 25 trees ("n_estimators"), each fit to at most
            50,000 donors ("max_samples", None for no limit), every
            predictor tried at each split ("max_features"), and
            RandomForestClassifier's own defaults for the rest. Each
            recipient draws from one tree, so more trees are slower but
            not better. More donors for each tree does give closer
            matches, but takes more memory. Every donor can be drawn,
            whatever max_samples is. "max_features" of "sqrt" is faster,
            but the matches aren't as good. Bigger leaves
            ("min_samples_leaf") predict better, but impute worse. No
            native categorical predictor handling (same restriction as
            RandomForest()) - model= can be a plain column list or an
            R-style formula string. Text predictors are one-hot encoded
            in either; a category stored as a number needs the formula's
            C(...).
        donate_list : list[str], optional
            Additional variables to impute together from the same matched
            donor, by default None.
        donate_by : list[str] | str | None, optional
            Grouping variable(s) - donors are only matched within the
            recipient's own group, by default None.
        random_share : float, optional
            Fraction of data to use for fitting, by default 1.0.
        steps : list, optional
            Impute it in steps: expressions of the variable itself, such as
            [pl.col("education") >= 39, pl.col("education") >= 43], each a
            y/n or a category (e.g. the major group of an occupation). Each
            step has its own forest, fit to the people it can still make a
            difference for given their answers to the ones before. The
            value is the one of the donor in the last step. By default
            None: one forest for all of the categories.
        split_within : bool, optional
            With steps=, where more than one category is left at the end, fit
            another forest within each group of them to choose. By default
            False.
        group_levels : list[str] | list[list[str]], optional
            Groups for predictors with many categories, which trees hardly
            use otherwise. How each group's donors answered is a predictor.
            A list of names is nested groups, from largest to smallest, such
            as ["major_group", "occupation"]: small groups are pulled toward
            the one they're in. A list of lists is separate sets of groups,
            such as [["major_group", "occupation"], ["state"]]. By default
            None. See SRMI.add().

        Returns
        -------
        dict
            Multinomial parameter dictionary
        """
        if parameters is None:
            parameters = {}

        if donate_list is None:
            donate_list = []

        if donate_by is None:
            donate_by = []
        elif type(donate_by) is str:
            donate_by = [donate_by]

        return {
            "parameters": parameters,
            "donate_list": donate_list,
            "donate_by": donate_by,
            "random_share": random_share,
            **Parameters._category_steps(steps, split_within),
            **Parameters._category_groups(group_levels),
        }

    @staticmethod
    def OrderedCategorical(
        categories: list | None = None,
        parameters: dict | None = None,
        estimator: Callable[[], object] | None = None,
        error: ErrorDraw | None = None,
        random_share: float = 1.0,
        categorical_feature: list[str] | str | None = None,
        estimator_prepare_data: Callable[[object, object], tuple[object, object]]
        | None = None,
        donate_list: list[str] | None = None,
        donate_by: list[str] | str | None = None,
        knearest: int | None = None,
        cv_folds: int | str | None = None,
        steps: list | None = None,
        split_within: bool = False,
        group_levels: list[str] | list[list[str]] | str | None = None,
    ) -> dict:
        """
        Parameters for imputing an ordered categorical variable, such as an
        education level or how healthy someone is. What's imputed is always
        the category of someone who answered.

        By default it's Multinomial()'s hot deck (each recipient gets one
        tree of a RandomForestClassifier, at random, and a donor from its leaf
        in that tree), with trees that use the order: they predict whether
        it's at least the second category, at least the third, and so on.

        With error=, it's a regression of the categories' ranks (0, 1, 2,
        ...), and a donor with a similar average rank. That treats the
        categories as equally far apart, and someone who could be at either
        end like someone in the middle.

        Parameters
        ----------
        categories : list, optional
            Every observed value of impute_var, ordered from
            lowest/coarsest to highest/finest (e.g.
            ["less_than_hs", "hs_grad", "some_college", "college_grad"]).
            Imputation raises if any observed value isn't in this list.
            Needed in a Variable. SRMI.add_category() fills it in.
        parameters : dict, optional
            Keyword arguments for the forest: scikit-learn's
            RandomForestClassifier, with Multinomial()'s defaults, or with
            error=, RandomForestRegressor, with RandomForest()'s. Ignored if
            estimator is set. By default None.
        estimator : Callable[[], object], optional
            Zero-arg factory for a fresh, unfitted mean-regression
            estimator (e.g. `lambda: XGBRegressor(...)` or
            `lambda: CatBoostRegressor(...)`) of the ranks, same shape as
            SklearnModel()'s `factory`. By default None. Setting it, or
            knearest, sets error to pmm unless you pass one.
        error : ErrorDraw, optional
            By default None: the hot deck. pmm uses one of the knearest
            donors on the average rank, and leaf one that shares leaves
            with the recipient (`estimator` has to be a random forest with
            .apply(), such as a RandomForestRegressor).
            Random isn't available: a category plus an error isn't one.
        random_share : float, optional
            Fraction of data to use for fitting, by default 1.0.
        categorical_feature : list[str] | str | None, optional
            Predictor columns to cast to a fixed-category dtype before
            fitting, for an estimator with native categorical handling
            (XGBoost/CatBoost) - see RandomForest()/XGBoost()'s
            docstring. By default None.
        estimator_prepare_data : Callable[[df_model, df_impute], (df_model, df_impute)], optional
            See SklearnModel()'s prepare_data docstring. By default None.
        donate_list : list[str], optional
            Additional variables to impute together from the same
            matched donor, by default None.
        donate_by : list[str] | str | None, optional
            Grouping variable(s) - donors are only matched within the
            recipient's own group, by default None.
        knearest : int, optional
            For error=pmm, the number of donors to draw from, by default 10.
        cv_folds : int | str, optional
            For error=pmm, the number of groups to predict donors with
            models that weren't fit on them (see
            Parameters._tabular_ml_params). By default None: a random
            forest's out-of-bag predictions, or "auto" for estimators
            without them. 0 turns it off.
        steps : list, optional
            Impute it in steps: expressions of the variable itself, such as
            [pl.col("education") >= 39, pl.col("education") >= 43], each a
            y/n or a category (e.g. the major group of an occupation). Each
            step has its own forest, fit to the people it can still make a
            difference for given their answers to the ones before. The
            value is the one of the donor in the last step. By default
            None: one forest for all of the categories.
        split_within : bool, optional
            With steps=, where more than one category is left at the end, fit
            another forest within each group of them to choose. By default
            False.
        group_levels : list[str] | list[list[str]], optional
            Groups for predictors with many categories, which trees hardly
            use otherwise. How each group's donors answered is a predictor.
            A list of names is nested groups, from largest to smallest, such
            as ["major_group", "occupation"]: small groups are pulled toward
            the one they're in. A list of lists is separate sets of groups,
            such as [["major_group", "occupation"], ["state"]]. By default
            None. See SRMI.add().

        Returns
        -------
        dict
            OrderedCategorical parameter dictionary
        """
        if parameters is None:
            parameters = {}

        if error is None and (estimator is not None or knearest is not None):
            error = Parameters.ErrorDraw.pmm
        if error == Parameters.ErrorDraw.Random:
            message = (
                "Parameters.OrderedCategorical(): error=ErrorDraw.Random isn't available, because a category plus a "
                "random error isn't a category. Leave out error=, or use ErrorDraw.pmm or ErrorDraw.leaf"
            )
            logger.error(message)
            raise ValueError(message)
        if estimator is not None:
            Parameters._needs_leaves("OrderedCategorical", error, estimator)
        if cv_folds is not None and error != Parameters.ErrorDraw.pmm:
            logger.warning(
                "Parameters.OrderedCategorical(): cv_folds= is for error=ErrorDraw.pmm, so it will be ignored."
            )
        if error is not None and estimator is None:
            regressor = Parameters._random_forest_defaults(parameters)

            def estimator():
                return random_forest_regressor(regressor)

        if categorical_feature is None:
            categorical_feature = []
        elif type(categorical_feature) is str:
            categorical_feature = [categorical_feature]

        if donate_list is None:
            donate_list = []

        if donate_by is None:
            donate_by = []
        elif type(donate_by) is str:
            donate_by = [donate_by]

        steps = Parameters._category_steps(steps, split_within)
        if steps and error is not None:
            raise ValueError("OrderedCategorical: steps= is for the default hot deck, without error=")
        groups = Parameters._category_groups(group_levels)

        return {
            "categories": None if categories is None else list(categories),
            **steps,
            **groups,
            "parameters": parameters,
            "estimator": estimator,
            "error": error,
            "random_share": random_share,
            "categorical_feature": categorical_feature,
            "estimator_prepare_data": estimator_prepare_data,
            "donate_list": donate_list,
            "donate_by": donate_by,
            "knearest": 10 if knearest is None else knearest,
            "cv_folds": cv_folds,
        }

    @staticmethod
    def TwoSampleRegression(
        model: "Parameters.RegressionModel" = None,
        is_boolean: bool = False,
        bins: int = 10,
        bin_by: list[str] | str | None = None,
        percentile_cuts: list[float] | None = None,
        save_percentile_cuts: bool = False,
        round_impute_var_digits: int = 4,
        continuous_qtiles_y_cuts: list[float] | None = None,
        continuous_qtiles_interpolate_by_bin: bool = False,
        min_n_x_var: int = 0,
        draw_error: bool = False,
        random_share: float = 1.0,
        save_disclosure_support: bool = False,
        path_save: str = "",
        path_load: str = "",
        load_from_save: bool = False,
    ) -> dict:
        """
        Parameters for two-sample regression imputation.

        Fits a regression (OLS/Logit) on one sample, then imputes a
        (possibly different) sample by binning the predicted yhat into
        percentile groups and drawing from the EMPIRICAL distribution of y
        within each bin - never a value predicted directly by the model.
        Unlike pmm/leaf error draws, nothing is donated from one recipient
        row to another; every draw comes from the model sample's own
        observed y values (or residuals, if draw_error=True), aggregated
        per bin.

        The fitted model (coefficients, bin cutoffs, per-bin distribution)
        can be persisted to disk (path_save) and reloaded later
        (path_load/load_from_save) to impute a genuinely separate sample
        that was never in memory at the same time as the model sample -
        the "two-sample" in the name. Persistence is plain CSV/JSON files
        in a variable-specific folder (never pickle - not reliably
        portable across machines/environments/library versions - and
        never a bundled archive either, so every file can be opened
        directly without an extraction step).

        Text predictors, and those in SRMI(categorical=, ordered=), are
        categories: each one's coefficient is its difference from the
        average category. They're saved too, by name, so the other file
        needs the same ones. For someone in a category that nobody had, a
        saved model is an error that says which, and one that's fit in the
        same run uses the average category, with a warning. model= has to
        be a list of predictors for this, not a formula with C(...).

        Parameters
        ----------
        model : Parameters.RegressionModel, optional
            OLS or Logit, by default RegressionModel.OLS (Logit if
            is_boolean=True and model isn't passed explicitly).
        is_boolean : bool, optional
            Whether impute_var is binary, by default False. Controls both
            the default model choice and the draw mechanism: bin-level
            P(y=1) + a Bernoulli draw, instead of a bin-level empirical
            quantile distribution.
        bins : int, optional
            Number of percentile bins to split predicted yhat into, by
            default 10 - each bin gets its own P(y=1) (boolean) or
            empirical quantile distribution (continuous) to draw from.
        bin_by : list[str] | str | None, optional
            Additional grouping columns - compute a separate distribution
            per (bin_by, prediction bin) cell instead of per prediction
            bin alone, by default None.
        percentile_cuts : list[float] | None, optional
            Explicit bin cut points (0-100 scale) instead of `bins` evenly
            spaced ones, by default None.
        save_percentile_cuts : bool, optional
            Freeze the bin cutoffs the first time they're computed under
            path_save, reusing the same cutoffs on every later call (e.g.
            across SRMI's repeated iterations) instead of recomputing them
            fresh each time - keeps disclosure-reviewed bin boundaries
            stable while the regression and distribution still refit every
            call. Independent of load_from_save, which freezes everything.
            By default False.
        round_impute_var_digits : int, optional
            Digits to DRB-round (see utilities.rounding.drb_round_table)
            the predicted score and impute_var to before computing bin
            cutoffs/distributions and before persisting them, by default
            4.
        continuous_qtiles_y_cuts : list[float] | None, optional
            Quantile levels (0-1 scale) of the empirical y (or residual)
            distribution to compute per bin, later interpolated between to
            draw a value - see utilities.draw_from_quantiles. By default
            [0.1, 0.25, 0.5, 0.75, 0.9] if None.
        continuous_qtiles_interpolate_by_bin : bool, optional
            Compute the Census-style interpolation interval
            (Statistics(quantile_interpolated=True)) separately within
            each bin instead of once globally, by default False - more
            accurate when bins vary a lot in spread, at the cost of time.
        min_n_x_var : int, optional
            Minimum non-zero observations required per predictor to keep
            it in the model, by default 0 (no restriction) - for
            disclosure, same as _build_model_matrix's min_n_x_var. For a
            category, the people in it: smaller ones aren't saved, and are
            imputed as the average category.
        draw_error : bool, optional
            Draw from the bin's empirical distribution of residuals
            (yhat - y) and add the draw to yhat, instead of drawing
            directly from the bin's empirical distribution of y itself.
            Only meaningful when is_boolean=False. By default False.
        random_share : float, optional
            Fraction of the model sample to fit on, by default 1.0.
        save_disclosure_support : bool, optional
            Also persist a disclosure-review audit trail alongside the
            model (only when path_save is set): the exact record count in
            every (bin_by, prediction bin) cell the distribution was
            built from, and how many model+recipient records land
            exactly on each bin cutoff (relevant when the underlying data
            has heaping/rounding). Never affects the fitted model, the
            cutoffs, or the draw itself - purely an extra file for a
            human reviewer to check cell sizes with. By default False -
            these are real record counts, so leave this off unless
            someone is actually going to review them.
        path_save : str, optional
            Directory to persist the fitted model/cutoffs/distribution to
            (as plain files under f"{path_save}/{impute_var}/"), by
            default "" (don't persist).
        path_load : str, optional
            Directory to load a previously-persisted model from when
            load_from_save=True, by default "" (falls back to path_save).
        load_from_save : bool, optional
            Skip fitting entirely and impute purely from a previously
            persisted model (path_load/path_save) - the model sample
            doesn't need to be present in this run at all. By default
            False.

        Returns
        -------
        dict
            Two-sample regression parameter dictionary
        """
        if model is None:
            model = (
                Parameters.RegressionModel.Logit
                if is_boolean
                else Parameters.RegressionModel.OLS
            )

        if model not in (
            Parameters.RegressionModel.OLS,
            Parameters.RegressionModel.Logit,
        ):
            message = (
                "Parameters.TwoSampleRegression(): only OLS/Logit are "
                "supported - a portable plain-text persisted model needs "
                "linear coefficients, which tree/ensemble estimators "
                "don't have."
            )
            logger.error(message)
            raise ValueError(message)

        if percentile_cuts is None:
            percentile_cuts = []

        if bin_by is None:
            bin_by = []
        elif type(bin_by) is str:
            bin_by = [bin_by]

        if continuous_qtiles_y_cuts is None:
            continuous_qtiles_y_cuts = [0.1, 0.25, 0.5, 0.75, 0.9]

        if path_load == "":
            path_load = path_save

        return deepcopy(locals())


class _CategoricalEstimator:
    """
    The "estimator" of XGBoost()/CatBoost(): call it for a fresh, unfitted
    model. Holds the categorical predictors, which the model and the data prep
    have to agree on - see Parameters._with_categorical_feature.
    """

    def __init__(self, parameters: dict, categorical_feature: list[str]):
        self.parameters = parameters
        self.categorical_feature = list(categorical_feature)

    def with_categorical_feature(self, categorical_feature: list[str]):
        return type(self)(self.parameters, categorical_feature)

    def prepare_data(self, df_model, df_impute):
        """
        The categorical predictors as Enums. Any other text column is an
        error (SRMI names the ones in the data, but not one that's made
        during the run). CatBoost would read it as a number, which
        usually kills Python (segfault, catboost 1.2.10) instead of raising.
        """
        import polars as pl

        undeclared = [
            coli
            for coli, dtype in df_model.schema.items()
            if dtype in (pl.String, pl.Categorical, pl.Enum)
            and coli not in self.categorical_feature
        ]
        if undeclared:
            message = (
                f"{self.name}: text predictor(s) {undeclared} aren't declared "
                f"categorical - name them in "
                f"Parameters.{self.name}(categorical_feature=...)."
            )
            logger.error(message)
            raise ValueError(message)

        to_enum = Parameters._categorical_enum_prepare_data(self.categorical_feature)
        return to_enum(df_model, df_impute)


def _xgboost_with_codes():
    """XGBRegressor for xgboost before 3 (the newest for Python 3.9), which can't read polars' categories."""
    import polars as pl
    from xgboost import XGBRegressor as Regressor

    def codes(X):
        return X.with_columns(pl.col(pl.Enum).to_physical()).to_numpy().astype(float) if isinstance(X, pl.DataFrame) else X

    #   (the same name: xgboost and scikit-learn look at it)
    class XGBRegressor(Regressor):
        def fit(self, X, y, **settings):
            self.feature_types = ["c" if dtype == pl.Enum else "q" for dtype in X.dtypes]
            return super().fit(codes(X), y, **settings)

        def predict(self, X, **settings):
            return super().predict(codes(X), **settings)

        def apply(self, X, **settings):
            return super().apply(codes(X), **settings)

    return XGBRegressor


class _XGBoostEstimator(_CategoricalEstimator):
    name = "XGBoost"

    def __call__(self):
        import xgboost
        from xgboost import XGBRegressor

        if self.categorical_feature and int(xgboost.__version__.split(".")[0]) < 3:
            XGBRegressor = _xgboost_with_codes()
        return XGBRegressor(
            enable_categorical=bool(self.categorical_feature), **self.parameters
        )


class _CatBoostEstimator(_CategoricalEstimator):
    name = "CatBoost"

    def __call__(self):
        from catboost import CatBoostRegressor

        #   (a tuple, and only if there are any: scikit-learn's clone(), which
        #       tuning uses, fails for the list CatBoost copies)
        categorical = {"cat_features": tuple(self.categorical_feature)} if self.categorical_feature else {}
        return CatBoostRegressor(**{**categorical, "verbose": 0, **self.parameters})

    def prepare_data(self, df_model, df_impute):
        """Also, nulls in a categorical column become their own category (CatBoost doesn't take nulls there)."""
        import polars as pl

        fill = [
            pl.col(coli).cast(pl.String).fill_null("___missing___")
            for coli in self.categorical_feature
            if coli in df_model.columns
        ]
        return super().prepare_data(
            df_model.with_columns(fill), df_impute.with_columns(fill)
        )
