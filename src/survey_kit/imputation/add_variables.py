"""
SRMI.add() and SRMI.add_two_part(): what's missing and who each variable
applies to, worked out on srmi.df, and its Variable added to srmi.variables.
"""

from __future__ import annotations

import re
from contextlib import contextmanager

import narwhals as nw
import polars as pl

from .. import logger
from ..utilities.dataframe import apply_expr
from ..utilities.inputs import list_input
from . import groups as unit_groups
from . import imputer as own_model
from . import same_as as same_answers
from .parameters import Parameters, uses_missing_values
from .utilities.auto_detect import _apply_categorical_feature
from .utilities.category_steps import step_codes
from .utilities.group_sets import as_given, group_columns, group_sets
from .utilities.small_categories import many_small
from .variable import Variable, default_parameters, missing_predictors_message

_TEMPORARY = ["___value___", "___missing___", "___universe___", "___all_missing___"]


@contextmanager
def unchanged_if_it_fails(srmi):
    """After a mistake, the SRMI is as it was, so the variable can be added again."""
    before = (
        srmi.df, list(srmi.variables), list(srmi.added), dict(srmi.universes), dict(srmi.categories),
        dict(srmi.universe_uses), dict(srmi.universe_steps),
    )  # fmt: skip
    sources = {name: list(group.sources) for name, group in srmi.groups.items()}
    try:
        yield
    except Exception:
        (
            srmi.df, srmi.variables, srmi.added, srmi.universes, srmi.categories,
            srmi.universe_uses, srmi.universe_steps,
        ) = before  # fmt: skip
        for name, group in srmi.groups.items():
            group.sources = sources[name]
        raise


def _use_others(srmi, name: str, dtype, unit: str | None) -> None:
    """SRMI.Household: the partner's and other members' answers to this one can be predictors."""
    if unit is not None or not (dtype.is_numeric() or dtype in (nw.Boolean, pl.Boolean)):
        return
    for group_name, group in srmi.groups.items():
        if group.automatic and name not in group.sources and _can_add_up(srmi, group_name, name):
            group.sources.append(name)


def _can_add_up(srmi, group_name: str, name: str) -> bool:
    """Not several people's categories: only a partner's, who's one person."""
    return group_name == "couple" or srmi.categories.get(name, []) is not None


def add(
    srmi, name, value, missing, universe, unit, no_value, first_alone, before, settings, same_as=None,
) -> None:  # fmt: skip
    _check(srmi, [name], unit, before)
    asked = universe
    parent, universe = _split_universe(srmi, name, universe, before)
    df = _with_columns(
        srmi,
        {
            "___value___": nw.col(name) if value is None else value,
            "___missing___": missing,
            "___universe___": universe,
        },
    )
    dtype = df.collect_schema()["___value___"]
    is_text = dtype != nw.Boolean and not dtype.is_numeric()
    if no_value is None and not is_text:
        no_value = False if dtype == nw.Boolean else 0
    elif no_value is None and asked is not None:
        _fail(name, f"it's {dtype}, so pass no_value=, what it is for people outside its universe")
    elif isinstance(no_value, str) and not is_text:
        _fail(name, f"it's {dtype}, so no_value= can't be text ({no_value!r})")
    known = (
        nw.when(~(_cleared(srmi, parent, unit) | nw.col("___missing___")))
        .then(nw.col("___value___"))
    )
    srmi.df = (
        df.with_columns(known.alias("___value___"))
        .with_columns(
            #   (everyone's in it if there's no universe=)
            (
                nw.col("___value___")
                if asked is None
                else nw.when(_outside(parent)).then(nw.lit(no_value)).otherwise(nw.col("___value___"))
            ).alias(name),
            *_asked(name, universe),
        )
        .drop(_TEMPORARY)
        .to_native()
    )
    _use_others(srmi, name, dtype, unit)
    if _settings(srmi, settings)["modeltype"] == Variable.ModelType.TwoSampleRegression:
        #   (it can't draw a group's members one at a time)
        settings = {"within_unit": False, **settings}
    #   (added at the end: it can be several variables)
    transforms = settings.get("transforms")
    variable = Variable(
        name,
        parent=parent,
        unit=unit,
        sample=_sample(name, universe),
        no_value=no_value,
        **_settings(srmi, {key: value for key, value in settings.items() if key != "transforms"}),
    )
    variable.has_universe = asked is not None
    _drop_after_run(srmi, [variable], name)
    if same_as is not None:
        if first_alone:
            _fail(name, "same_as= and first_alone=True can't be used together")
        if problem := same_answers.check(srmi, name, dtype, same_as):
            _fail(name, problem)
        yes_no = _settings(srmi, {"model": settings["model"]} if "model" in settings else {})
        variables = same_answers.split(srmi, variable, same_as, yes_no)
    else:
        variables = _split_first(srmi, variable) if first_alone else [variable]
    if transforms is not None:
        _add_transforms(variables, transforms)
    _append(srmi, {name: variables}, before, everything="model" not in settings)
    srmi.universes[name] = asked


#   The models that impute a category
_CATEGORY_MODELS = (
    Variable.ModelType.Multinomial,
    Variable.ModelType.OrderedCategorical,
    Variable.ModelType.HotDeck,
    Variable.ModelType.StatMatch,
)


def add_category(
    srmi, name, ordered, categories, steps, split_within, value, missing, universe, unit, no_value, first_alone,
    before, group_levels, settings, same_as=None,
) -> None:
    MT = Variable.ModelType
    _check(srmi, [name], unit, before)
    given = settings.get("parameters")
    defined = srmi.categories.get(name)
    if ordered is None:
        if categories is not None and defined is None:
            _fail(name, "categories= is for a variable whose categories have an order: add ordered=True")
        ordered = defined is not None or settings.get("modeltype") == MT.OrderedCategorical
    if not ordered and categories is not None:
        _fail(name, "categories= is the order of the categories, so it can't go with ordered=False")
    if universe is not None and no_value is None:
        _fail(name, "pass no_value=, what it is for people outside its universe")

    answers = _answers(srmi, name, value, missing, universe, unit, before)
    if answers.dtype == pl.Boolean:
        _fail(name, "it's True/False. Use add(), which doesn't need to know more about it")
    if not answers.dtype.is_numeric() and (
        sources := [g for g, group in srmi.groups.items() if name in group.sources]
    ):
        _fail(name, f"it's text, so the others' values can't be added up: take it out of {sources[0]!r}'s sources")

    srmi.categories[name] = [] if ordered else None
    _use_others(srmi, name, answers.dtype, unit)
    order = None
    if ordered:
        order = categories or (given or {}).get("categories") or defined
        order = category_order(srmi, name, answers.dtype, order)
        found = answers.cast(pl.String).to_list() if answers.dtype in _TEXT else answers.to_list()
        if order and (unlisted := set(found) - set(order)):
            _fail(name, f"its values include {sorted(unlisted, key=str)}, which aren't in categories={order}")

    if ordered and _steps_with_lightgbm(srmi, name, answers, steps, settings, same_as):
        settings = _lightgbm_steps(srmi, name, answers, order, steps, split_within, group_levels, settings)
        add(srmi, name, value, missing, universe, unit, no_value, first_alone, before, settings)
        srmi.categories[name] = order
        return

    default = MT.OrderedCategorical if ordered else MT.Multinomial
    if srmi.defaults.modeltype in (MT.HotDeck, MT.StatMatch) and given is None:
        default = srmi.defaults.modeltype
    modeltype = settings.get("modeltype") or default
    if modeltype not in _CATEGORY_MODELS and not isinstance(modeltype, own_model.Imputer):
        _fail(
            name,
            f"{modeltype.name} imputes numbers, not categories. Leave out modeltype=, or use Multinomial, "
            "OrderedCategorical, a hot deck or your own model",
        )
    if modeltype in (MT.Multinomial, MT.OrderedCategorical):
        defaults = srmi.defaults
        if given is None and defaults.modeltype == modeltype:
            given = defaults.parameters or None
        parameters = dict(given if given is not None else getattr(Parameters, modeltype.name)())
        if modeltype == MT.OrderedCategorical:
            if "categories" not in parameters:
                _fail(name, "parameters= has to be from Parameters.OrderedCategorical(), or set modeltype= too")
            if (parameters["categories"] or order or []) != (order or []) and order:
                _fail(name, f"parameters= has different categories, {parameters['categories']}, than {order}")
            parameters["categories"] = order or sorted(answers.to_list())
        elif "categories" in parameters:
            _fail(name, "parameters= is from Parameters.OrderedCategorical(), so it needs ordered=True")
        if steps is not None or split_within:
            parameters.update(Parameters._category_steps(steps, split_within))
        if group_levels:
            settings = with_group_levels(
                srmi, name, group_levels, {**settings, "modeltype": modeltype, "parameters": parameters}
            )
            parameters = settings["parameters"]
        if parameters.get("steps"):
            if parameters.get("error") is not None:
                _fail(name, "steps= is for the default hot deck, without error=")
            _check_steps(name, answers, parameters["steps"])
        settings = {**settings, "parameters": parameters}
    elif steps is not None or split_within:
        _fail(name, f"steps= is for Multinomial and OrderedCategorical, not {modeltype}")
    elif group_levels:
        settings = with_group_levels(srmi, name, group_levels, {**settings, "modeltype": modeltype})

    add(
        srmi, name, value, missing, universe, unit, no_value, first_alone, before,
        {**settings, "modeltype": modeltype}, same_as,
    )  # fmt: skip
    srmi.categories[name] = order
    if same_as is not None:
        #   (the same categories, unless SRMI() or add_category() says otherwise)
        srmi.categories.setdefault(same_as, order)


def _steps_with_lightgbm(srmi, name: str, answers: pl.Series, steps, settings: dict, same_as) -> bool:
    """An ordered category's steps, if they're all yes/nos, unless another model is asked for."""
    MT = Variable.ModelType
    asked = settings.get("modeltype")
    if asked not in (None, MT.LightGBM):
        return False
    if steps is None:
        return False
    steps = steps if isinstance(steps, (list, tuple)) else [steps]
    if asked is None:
        given = settings.get("parameters")
        other_default = srmi.defaults.modeltype in (MT.OrderedCategorical, MT.HotDeck, MT.StatMatch)
        if same_as is not None or (given is None and other_default) or (given is not None and "quantiles" not in given):
            return False
    _check_steps(name, answers, steps)
    if all(codes.max() < 2 for codes in step_codes(answers, steps)):
        return True
    if asked is None:
        return False
    _fail(name, "LightGBM's steps have to be yes/nos, such as pl.col('education') >= 39. Leave out modeltype=")


def _lightgbm_steps(srmi, name, answers, order, steps, split_within, group_levels, settings: dict) -> dict:
    MT = Variable.ModelType
    given = settings.get("parameters")
    if given is None and srmi.defaults.modeltype in (None, MT.LightGBM):
        given = srmi.defaults.parameters
    settings = with_group_levels(
        srmi, name, group_levels, {**settings, "modeltype": MT.LightGBM, "parameters": given or Parameters.LightGBM()}
    )
    parameters = {
        **settings["parameters"],
        **Parameters._category_steps(steps, split_within),
        "categories": order or sorted(answers.to_list()),
    }
    if not answers.dtype.is_numeric():
        parameters["match_on"] = None
    return {**settings, "parameters": parameters}


_TEXT = (pl.String, pl.Categorical, pl.Enum)


def _answers(srmi, name, value, missing, universe, unit, before) -> pl.Series:
    """The different answers of the people it was asked of."""
    parent, rest = _split_universe(srmi, name, universe, before)
    df = _with_columns(
        srmi,
        {
            "___value___": nw.col(name) if value is None else value,
            "___missing___": missing,
            "___universe___": rest,
        },
    )
    unknown = _outside(parent) | _cleared(srmi, parent, unit) | nw.col("___missing___")
    answers = df.filter(~unknown).select(nw.col("___value___").alias(name)).unique().drop_nulls()
    return answers.to_polars()[name].sort()


def _check_steps(name: str, answers: pl.Series, steps: list) -> None:
    try:
        codes = step_codes(answers, steps)
    except ValueError as error:
        logger.error(str(error))
        raise
    if same := [i for i, code in enumerate(codes, 1) if len(set(code)) < 2 and len(answers) > 1]:
        _fail(name, f"step {same[0]} is the same for all of its categories: {answers.to_list()[:10]}")


def category_order(srmi, name: str, dtype, categories: list | None) -> list:
    """The categories from lowest to highest. []: numbers, in their own order."""
    if categories:
        categories = list(categories)
        if len(set(categories)) < len(categories) or len(categories) < 2:
            _fail(name, f"its categories have to be at least two different values, and are {categories}")
        return categories
    if dtype.is_numeric():
        return []
    if name in srmi.category_orders:
        return srmi.category_orders[name]
    _fail(name, "it's text, so the order isn't known: list its categories from lowest to highest")


def define_categories(srmi, categorical: list[str] | None, ordered: dict | list | None) -> None:
    """SRMI(categorical=, ordered=). A column can also be made later, by add(value=)."""
    categorical = [categorical] if isinstance(categorical, str) else list(categorical or [])
    if not isinstance(ordered, dict):
        ordered = dict.fromkeys([ordered] if isinstance(ordered, str) else ordered or [])
    if both := [name for name in ordered if name in categorical]:
        _fail(both[0], "it's in both categorical= and ordered=")
    schema = srmi.df.schema if srmi.df is not None else {}
    for name in categorical:
        srmi.categories[name] = None
    for name, order in ordered.items():
        if name in schema and schema[name] != pl.Boolean:
            order = category_order(srmi, name, schema[name], order)
        srmi.categories[name] = list(order or [])
    #   (a y/n is the same either way)
    for name in [*categorical, *ordered]:
        if schema.get(name) == pl.Boolean:
            del srmi.categories[name]


def add_two_part(
    srmi, name, yn_var, value, yn, missing, yn_missing, universe, unit, shared, first_alone, before, transforms,
    group_levels, settings,
) -> None:
    if name in srmi.categories:
        _fail(name, "it's a category in SRMI(categorical=, ordered=), and add_two_part() is for amounts")
    _check(srmi, [yn_var, name], unit, before)
    asked = universe
    parent, universe = _split_universe(srmi, name, universe, before)
    amount = nw.col("___value___")
    from_amount = yn is None and yn_var not in srmi.df.columns
    df = _with_columns(
        srmi,
        {
            "___value___": nw.col(name) if value is None else value,
            "___missing___": missing,
            "___yn_missing___": yn_missing,
            "___universe___": universe,
        },
    )
    yn = (amount != 0) if from_amount else nw.col(yn_var) if yn is None else yn
    df = apply_expr(df, "with_columns", yn.alias("___yn___"))
    if df.collect_schema()["___yn___"] != nw.Boolean:
        raise ValueError(f"{yn_var} has to be True/False: pass yn=, e.g. yn=pl.col({yn_var!r}) == 1")

    cleared = _cleared(srmi, parent, unit)
    yn_missing = nw.col("___yn_missing___")
    if from_amount:
        #   A flagged 0 doesn't say whether there was any
        yn_missing = yn_missing | (nw.col("___missing___") & (amount == 0))
    df = df.with_columns(
        nw.when(_outside(parent))
        .then(nw.lit(False))
        .when(cleared | yn_missing)
        .then(None)
        .otherwise(nw.col("___yn___"))
        .alias(yn_var)
    )
    srmi.df = (
        df.with_columns(
            nw.when(~nw.col(yn_var))
            .then(nw.lit(0))
            .when(nw.col(yn_var).is_null() | cleared | nw.col("___missing___"))
            .then(None)
            .otherwise(amount)
            .alias(name),
            *_asked(name, universe),
        )
        .drop([*_TEMPORARY, "___yn_missing___", "___yn___"])
        .to_native()
    )

    for column in (yn_var, name):
        _use_others(srmi, column, srmi.df.schema[column], unit)
    srmi.df, pair = Variable.two_part(
        srmi.df,
        name,
        yn_var=yn_var,
        parent=parent,
        unit=unit,
        sample=_sample(name, universe),
        **_settings(srmi, settings),
    )
    #   (no y/n to impute if none of it is missing)
    *yns, amount_variable = pair
    if group_levels:
        #   (for the amount only)
        given = {key: settings[key] for key in ["modeltype", "within_unit"] if key in settings}
        given["parameters"] = amount_variable.parameters
        amount_variable.parameters = with_group_levels(srmi, name, group_levels, given)["parameters"]
    amounts = [amount_variable]
    shared = shared or srmi.defaults.shared
    if shared is not None and unit is None and name in srmi.groups[shared].sources:
        found = unit_groups.detect_shared_values(srmi.df, srmi.groups, shared, [name])
        if found["shared"].item():
            srmi.df, amounts = Variable.shared_value(srmi.df, amount_variable, srmi.groups, shared)
            srmi.df = with_group_index(srmi.df, srmi.groups)
    if first_alone and len(amounts) == 1:
        amounts = _split_first(srmi, amount_variable)
    if transforms is not None:
        _add_transforms(yns + amounts, transforms)
    _drop_after_run(srmi, amounts, name)
    _append(srmi, {yn_var: yns, name: amounts}, before, everything="model" not in settings)
    srmi.universes[name] = asked


def _add_transforms(variables: list[Variable], transforms: Variable.Transforms) -> None:
    """One variable imputed in steps: pre before the first and post after the last, around their own."""
    first, last = variables[0].transforms, variables[-1].transforms
    first.pre = transforms.pre + first.pre
    first.pre_initialize = transforms.pre_initialize + first.pre_initialize
    last.post = last.post + transforms.post
    last.post_finalize = last.post_finalize + transforms.post_finalize
    last.post_between_draws = last.post_between_draws or transforms.post_between_draws


def _split_first(srmi, variable: Variable) -> list[Variable]:
    """first_alone=True, in the smallest group whose members see this variable of each other's."""
    name = variable.impute_var
    df = nw.from_native(srmi.df)
    sizes = {
        group: df.select(g.index_columns(group)).unique().shape[0]
        for group, g in srmi.groups.items()
        if name in g.sources
    }
    if not sizes or variable.unit is not None:
        raise ValueError(f"{name}: first_alone=True needs it in a group's sources=, and no unit=")
    srmi.df, variables = unit_groups.first_alone(
        srmi.df, variable, srmi.groups, max(sizes, key=sizes.get)
    )
    return variables


def finish(srmi) -> None:
    """In run(): what needs every variable to have been added."""
    if srmi.added:
        same_answers.prepare(srmi)
        _finish_models(srmi)
    if getattr(srmi, "auto_group_categoricals", False):
        _group_small_categories(srmi)
    _use_categories(srmi)
    _imputed_groups(srmi)
    _household_donated(srmi)
    _check_predictors(srmi)


#   The models that take group_levels=
_GROUPED_MODELS = [
    "LightGBM", "Multinomial", "OrderedCategorical", "Regression", "RandomForest", "XGBoost", "CatBoost", "SklearnModel"
]  # fmt: skip


def with_group_levels(
    srmi, name: str, group_levels: list[str] | list[list[str]] | str | None, settings: dict
) -> dict:
    """The settings, with group_levels= in parameters=."""
    if not group_levels:
        return settings
    group_levels = as_given(group_sets(group_levels))
    columns = group_columns(group_levels)
    resolved = _settings(srmi, settings)
    modeltype, parameters = resolved["modeltype"], resolved["parameters"]
    if own_model.draws(modeltype):
        _fail(
            name,
            f"{modeltype.name} makes its own draws, so group_levels= doesn't apply. It's for a model that returns "
            "Predictions. Or put the groups in predictors=, for your model to use"
        )
    if not isinstance(modeltype, own_model.Imputer) and getattr(modeltype, "name", "") not in _GROUPED_MODELS:
        _fail(name, f"group_levels= isn't available for {modeltype}. It is for {', '.join(_GROUPED_MODELS)}")
    schema = srmi.df.schema
    if unknown := [level for level in columns if level not in schema]:
        _fail(name, f"group_levels= has {unknown}, which isn't in the data")
    if name in columns:
        _fail(name, "its own group_levels= can't include it")
    if not parameters:
        parameters = default_parameters(modeltype, name)
    if parameters.get("group_levels"):
        _fail(name, "group_levels= is in parameters= too. Use only one of them")
    return {**settings, "parameters": {**parameters, "group_levels": group_levels}}


def _group_small_categories(srmi) -> None:
    """
    SRMI(auto_group_categoricals=): predictors with many small categories
    (see utilities/small_categories.py) are in group_levels= instead, each a set
    of its own, in every model with a list of predictors that can have groups.
    Once, before the run: the models are the same in every iteration.

    Without the optional polyagamma, a y/n's LightGBM model is linear: its
    predictions are only used to find similar people, so they don't have to be
    between 0 and 1. Other logits are left as they were.
    """
    models = [
        (v, v.model) for v in srmi.variables
        if isinstance(v.model, list) and getattr(v.modeltype, "name", "") in _GROUPED_MODELS
    ]  # fmt: skip
    if not models:
        return
    moved = {}
    for variable, found in many_small(srmi, {**srmi.categories, **_others_categories(srmi)}, models):
        parameters = variable.parameters or default_parameters(variable.modeltype, variable.impute_var)
        if variable.needs_polyagamma():
            how = "install survey-kit[polyagamma]"
            if (
                variable.modeltype != Variable.ModelType.LightGBM
                or parameters.get("error") != Parameters.ErrorDraw.pmm
            ):
                srmi._warn(f"{variable.impute_var}: {', '.join(found)} would be better as group_levels=. To use it, {how}")
                continue
            logger.info(f"{variable.impute_var}: linear, as it has groups. For a logit, {how}")
            parameters = {**parameters, "parameters": {**parameters["parameters"], "objective": "regression"}}
        levels = [*group_sets(parameters.get("group_levels")), *([name] for name in found)]
        weight = [variable.weight] if variable.weight else []
        variable.model = list(dict.fromkeys([*variable.model, *weight]))
        variable.parameters = parameters
        #   (nor in categorical_feature=)
        variable.exclude_variables_from_models(df=srmi.df, additional_exclude=list(found))
        variable.parameters = {**variable.parameters, "group_levels": as_given(levels)}
        for name, how_many in found.items():
            moved.setdefault(f"{name} ({how_many})", []).append(variable.impute_var)
    for name, variables in moved.items():
        logger.info(f"auto_group_categoricals: {name} is a group, not a predictor, for {', '.join(dict.fromkeys(variables))}")


def _has_user_steps(variable: Variable) -> bool:
    steps = variable.transforms
    return not all(
        (getattr(getattr(step, "delegate", None), "__module__", None) or "").startswith("survey_kit.")
        for step in [*steps.pre, *steps.pre_initialize, *steps.post, *steps.post_finalize]
    )


def _check_predictors(srmi) -> None:
    """
    Nobody's missing a predictor in a regression, except a category. (A list of
    predictors only: a formula has its own way to use them.)
    """
    imputed = {v.impute_var for v in srmi.variables} | {
        name for v in srmi.variables for name in (v.parameters or {}).get("donate_list") or []
    }
    #   (steps of the user's can fill them in, and an earlier run's implicates
    #       have what it imputed: then it's checked when it's imputed)
    can_change = srmi.is_continuing_srmi or any(_has_user_steps(v) for v in srmi.variables)
    schema = srmi.df.schema
    for variable in srmi.variables:
        needs_values = variable.modeltype in (Variable.ModelType.Regression, Variable.ModelType.TwoSampleRegression)
        if variable.modeltype == Variable.ModelType.SklearnModel:
            parameters = variable.parameters
            needs_values = parameters.get("estimator_prepare_data") is None and not uses_missing_values(
                parameters["estimator"]()
            )
        if not isinstance(variable.model, list) or not needs_values:
            continue
        predictors = [c for c in variable.model if c in schema and c not in imputed]
        categories = [c for c in predictors if schema[c] in _TEXT or c in srmi.categories]
        #   (nor who's in its universe, if that's imputed)
        if can_change or variable.sample.Where is not None:
            continue
        nulls = nw.from_native(srmi.df).lazy().select(nw.col(*predictors).null_count()).collect() if predictors else None
        if missing := [c for c in predictors if nulls[c].item() > 0 and c not in categories]:
            message = missing_predictors_message(variable, missing)
            logger.error(message)
            raise ValueError(message)


def check_category_model(srmi, variable: Variable) -> None:
    """A category can't be a prediction plus an error, or a value in between two answers."""
    if variable.impute_var not in getattr(srmi, "categories", {}):
        return
    parameters = variable.parameters or {}
    problem = None
    if variable.modeltype == Variable.ModelType.TwoSampleRegression:
        problem = "TwoSampleRegression imputes values in between the answers"
    elif parameters.get("error") == Parameters.ErrorDraw.Random:
        problem = "error=ErrorDraw.Random adds an error to a prediction, which isn't one of the answers"
    if problem:
        _fail(variable.impute_var, f"it's a category, and {problem}. Leave out modeltype=, or use error=ErrorDraw.pmm")


def _imputed_groups(srmi) -> None:
    """
    group_levels=["major_group", "occupation"], when occupation is imputed: which
    major group each one is in (see add_steps()). Until it's imputed,
    someone with a missing occupation has no major group either: the
    data's can be the real one of an answer that was hidden, or go with an
    occupation that isn't used.
    """
    imputed = {v.impute_var: v for v in srmi.variables}
    for variable in srmi.variables:
        variable.group_lookup = {}
    for variable in srmi.variables:
        pairs_of_groups = [
            (group, levels[-1])
            for levels in group_sets((variable.parameters or {}).get("group_levels"))
            for group in levels[:-1]
            if levels[-1] in imputed
        ]
        for group, smallest in pairs_of_groups:
            if group in imputed or group in imputed[smallest].group_lookup:
                continue
            pairs = srmi.df.lazy().select(smallest, group).drop_nulls().unique().collect().sort(smallest)
            if pairs[smallest].is_duplicated().any():
                two = pairs.filter(pl.col(smallest).is_duplicated())[smallest][0]
                _fail(
                    variable.impute_var,
                    f"{smallest} is imputed, and {two!r} is in more than one {group}, so which one goes with an "
                    f"imputed {smallest} isn't known. Make {group} missing where {smallest} is",
                )
            imputed[smallest].group_lookup[group] = [pairs[smallest].to_list(), pairs[group].to_list()]
            srmi.df = srmi.df.with_columns(larger_groups(srmi, smallest, {group: imputed[smallest].group_lookup[group]}))


def larger_groups(srmi, name: str, lookup: dict[str, list]) -> list[pl.Expr]:
    """
    The larger groups that go with a variable's values: {larger group: [values, groups]}.
    (None if nobody who reported a larger group has this value.)
    """
    schema = srmi.df.schema
    return [
        pl.col(name).replace_strict(values, groups, default=None).cast(schema[larger]).alias(larger)
        for larger, (values, groups) in lookup.items()
    ]


def has_donors(variable: Variable) -> bool:
    parameters = variable.parameters or {}
    return "donate_list" in parameters and parameters.get("error") != Parameters.ErrorDraw.Random


def add_steps(srmi) -> None:
    """
    What goes with an imputed value.

    - An imputed occupation comes with its donor's major group. Without a donor
      (it's copied from same_as=, or drawn by the user's own model), it's looked up.
    - A household's answer is copied from the householder to every member.
    """
    lookups = {v.impute_var: v.group_lookup for v in srmi.variables if getattr(v, "group_lookup", None)}
    PrePost = Variable.PrePost
    for variable in srmi.variables:
        name, unit = variable.impute_var, getattr(variable, "unit", None)
        first, last = [], []
        if unit is not None:
            dtype = nw.from_native(srmi.df).schema[name]
            first = [PrePost.NarwhalsExpression(srmi.groups[unit].broadcast_expr(unit, name, dtype))]
        if name in lookups and has_donors(variable):
            donated = variable.parameters["donate_list"] or []
            larger = [group for group in lookups[name] if group not in donated]
            #   (a copy: the parameters can be shared with other variables)
            variable.parameters = {**variable.parameters, "donate_list": [*donated, *larger]}
            variable.exclude_variables_from_models(df=srmi.df)
        else:
            name = (getattr(variable, "same_as", None) or [name])[0]
            if name in lookups:
                last = [PrePost.PolarsExpression(larger_groups(srmi, name, lookups[name]))]
        variable.transforms.post = [*first, *variable.transforms.post, *last]


def set_in_every_model(srmi, name: str, in_every_model: bool) -> None:
    """add(in_every_model=False): it's only used where it's in group_levels= (see _finish_models())."""
    for variable in srmi.variables:
        if variable.impute_var == name:
            variable.in_every_model = in_every_model


def set_household(srmi, names: list[str], partner_variables, household_variables, same_question, settings) -> None:
    """add(partner_variables=, household_variables=, same_question=): for the models of just these variables."""
    asked = {"couple": list_input(partner_variables), "hh": list_input(household_variables)}
    for group, variables in asked.items():
        if not variables:
            continue
        option = _HOUSEHOLD_OPTIONS[group]
        if group not in srmi.groups or not srmi.groups[group].automatic:
            _fail(names[-1], f"{option} needs SRMI(household=)" + (" with partner=" if group == "couple" else ""))
        if "model" in settings:
            columns = [srmi.groups[group].others_name(group, name) for name in variables]
            _fail(names[-1], f"model= has all of its predictors, so put {columns} there instead of using {option}")
    for variable in srmi.variables:
        if getattr(variable, "question", None) in names:
            variable.household = asked
            variable.same_question = same_question


#   The groups SRMI.Household makes, and add()'s option for the variables to use from each
_HOUSEHOLD_OPTIONS = {"couple": "partner_variables=", "hh": "household_variables="}


def _option(srmi, group: str, name: str) -> str:
    """Where it was listed."""
    if name not in srmi.groups[group].every_model:
        return _HOUSEHOLD_OPTIONS[group]
    return "partner_in_every_model=" if group == "couple" else "household_in_every_model="


def _asked_of(srmi, name: str) -> list[str]:
    """What's listed of a group's other members, for every model or for one."""
    for_one = [a for v in srmi.variables for a in getattr(v, "household", {}).get(name, [])]
    return list(dict.fromkeys([*srmi.groups[name].every_model, *for_one]))


def _household_variables(srmi) -> None:
    """
    The columns of what's listed of the partner and the others. For an imputed
    variable they change with it, so use_others_as_needed() makes them for each
    model. The rest don't change, and are made here, once.
    """
    imputed = {v.impute_var for v in srmi.variables}
    for name, group in _automatic(srmi).items():
        fixed = []
        for asked in _asked_of(srmi, name):
            if group.others_name(name, asked) in group.summaries:
                if asked in group.sources and asked in imputed:
                    _fail(asked, "it's imputed, and also a name in summaries=. Use another name there")
            elif asked in group.sources:
                continue
            elif asked not in srmi.df.columns:
                _fail(asked, f"it's in {_option(srmi, name, asked)}, but it isn't in the data")
            elif asked in imputed or (name == "hh" and not _is_number(srmi, name, asked)):
                _not_usable(srmi, asked, name)
            else:
                fixed.append(asked)
        if name == "couple":
            made = {group.others_name(name, asked): asked for asked in fixed}
            srmi.partner_columns.update(made)
            if new := [asked for column, asked in made.items() if column not in srmi.df.columns]:
                srmi.df = srmi.household_definition.add_partner(srmi.df, new)
        elif fixed:
            srmi.df = unit_groups.with_others(srmi.df, group, name, fixed)


def _household_donated(srmi) -> None:
    """Of what's listed, those that come with another variable from its donor change, too."""
    donated = {name for v in srmi.variables for name in [*unit_groups.changed_by(v), *getattr(v, "group_lookup", {})]}
    for name, group in _automatic(srmi).items():
        for asked in _asked_of(srmi, name):
            if asked in donated and asked not in group.sources and asked in srmi.df.columns:
                if group.others_name(name, asked) in group.summaries:
                    continue
                if not _is_number(srmi, name, asked):
                    _not_usable(srmi, asked, name)
                group.sources.append(asked)


def _is_number(srmi, group: str, name: str) -> bool:
    dtype = srmi.df.schema[name]
    return (dtype.is_numeric() or dtype == pl.Boolean) and _can_add_up(srmi, group, name)


def _not_usable(srmi, name: str, group: str) -> None:
    also = " that you impute for each person, or a variable that isn't imputed" if group == "couple" else ""
    category = "" if group == "couple" else ", and not a category"
    _fail(name, f"it's in {_option(srmi, group, name)}, so it has to be a number or a yes/no{also}{category}")


def _finish_models(srmi) -> None:
    srmi.universes, srmi.universe_steps = {}, {}
    if srmi.groups:
        #   Again, from the data as it is now
        unit_groups.validate(srmi.df, srmi.groups)
        srmi.df = unit_groups.with_features(srmi.df, srmi.groups)
        for group in srmi.groups.values():
            for column, summary in group.summaries.items():
                if missing := [name for name in summary.uses if name not in srmi.df.columns]:
                    _fail(column, f"summaries= makes it from {missing}, which isn't in the data")
        for name, group in _automatic(srmi).items():
            if group.alone_value is None and any(v.modeltype in _FEW_PREDICTORS for v in srmi.variables):
                group.alone_value = 0
            srmi.df = unit_groups.with_others(srmi.df, group, name, group.sources)
        _household_variables(srmi)
    _partner_categories(srmi)
    imputed = [v.impute_var for v in srmi.variables if not v.impute_var.startswith("___")]
    model = list(dict.fromkeys(srmi.defaults.predictors + srmi.added + imputed))
    for name, group in srmi.groups.items():
        if not getattr(group, "in_every_model", True):
            continue
        model.append(group.n_name(name))
        for source in group.sources:
            model.extend(group.feature_names(name, source))
    only_groups = {v.impute_var for v in srmi.variables if not getattr(v, "in_every_model", True)}
    model = [name for name in model if name not in only_groups]
    for variable in srmi.variables:
        if getattr(variable, "predict_from_everything", False):
            #   (its group_levels= are predictors in their own way)
            grouped = group_columns((variable.parameters or {}).get("group_levels"))
            also = getattr(variable, "also_predict_from", [])
            #   (and the group effects are fit unweighted, so the weight is a predictor: see SRMI.AddVariable())
            weight = [variable.weight] if grouped and variable.weight else []
            others = _others_answers(srmi, variable)
            variable.model = [name for name in dict.fromkeys([*model, *others, *also, *weight]) if name not in grouped]
            variable.exclude_variables_from_models(df=srmi.df)
    _check_household(srmi)


#   They can't choose among many predictors, or use missing ones
_FEW_PREDICTORS = (
    Variable.ModelType.Regression,
    Variable.ModelType.SklearnModel,
    Variable.ModelType.TwoSampleRegression,
)


def _automatic(srmi) -> dict:
    return {name: group for name, group in srmi.groups.items() if group.automatic}


def _others_answers(srmi, variable: Variable) -> list[str]:
    """The partner's and other members' answers to the same question, and what's listed for it or every model."""
    columns = []
    for name, group in _automatic(srmi).items():
        same = variable.question in group.sources and group.same_question and getattr(variable, "same_question", True)
        listed = [*group.every_model, *getattr(variable, "household", {}).get(name, [])]
        used = [group.others_name(name, asked) for asked in [*([variable.question] if same else []), *listed]]
        #   (and whether there's a partner, or how many others: 0 can be their answer, or nobody's)
        columns += [*used, group.n_name(name)] if used else []
    return columns


def use_others_as_needed(srmi) -> None:
    """The automatic groups' columns, in steps: made just before each model that uses them, and dropped after."""
    srmi.df = unit_groups._drop_columns(srmi.df, unit_groups.automatic_features(srmi.groups))
    Function = Variable.PrePost.Function
    for name, group in _automatic(srmi).items():
        for variable in srmi.variables:
            model = variable.model if isinstance(variable.model, list) else re.findall(r"\w+", variable.model or "")
            used = {*model, *group_columns((variable.parameters or {}).get("group_levels"))}
            steps = variable.transforms
            changed = unit_groups.changed_by(variable)
            if own := [column for column in group.summaries if column in used and set(changed) & set(group.summaries[column].uses)]:
                #   (they have the person's own value again when they're updated after it)
                without_me = dict(group=group, name=name, columns=own, without_me=True)
                steps.pre = [*steps.pre, Function(unit_groups.with_summaries, without_me)]
            sources = [source for source in group.sources if group.others_name(name, source) in used]
            if not sources:
                continue
            made = [group.others_name(name, source) for source in sources]
            #   (after the user's steps before it, which can change the answers)
            steps.pre = [*steps.pre, Function(unit_groups.with_others, dict(group=group, name=name, variables=sources))]
            drop = Function(unit_groups._drop_columns, dict(columns=made))
            if steps.post_between_draws:
                #   (post is also run between one member and the next, who needs them)
                steps.post_finalize = [drop, *steps.post_finalize]
            else:
                steps.post = [drop, *steps.post]


def _check_household(srmi) -> None:
    """
    Its columns are in a model, and not missing in a regression, which can't use
    missing values (people without a partner have them by default).
    """
    models = [(v, v.model if isinstance(v.model, list) else re.findall(r"\w+", v.model or "")) for v in srmi.variables]
    in_models = {name for _, model in models for name in model}
    if unused := [c for c in getattr(srmi, "household_columns", []) if c not in in_models and c != "no_partner"]:
        srmi._warn(f"household= made {unused}, which aren't in any model. Ask for them with add(household_variables=), or set in_every_model=True")
    can_be = getattr(srmi, "household_can_be_missing", [])
    schema = srmi.df.schema if can_be else {}
    missing = {
        name
        for name in can_be
        if name in schema
        and (schema[name].is_numeric() or schema[name] == pl.Boolean)
        and srmi.df[name].null_count()
    }
    for variable, model in models if missing else []:
        found = sorted(missing & set(model))
        if found and variable.modeltype == Variable.ModelType.Regression:
            message = (
                f"{variable.impute_var}: {found} are missing for people without a partner (or who live alone), and a "
                "regression can't use missing values. Set missing_value=0 in SRMI.Household(...)"
            )
            logger.error(message)
            raise ValueError(message)


def _partner_categories(srmi) -> None:
    """A partner's column is a category (categorical_feature=) if the one it's from is."""
    partners = getattr(srmi, "partner_columns", {})
    for variable in srmi.variables if partners else []:
        if not getattr(variable, "predict_from_everything", False):
            continue
        parameters = dict(variable.parameters or {})
        #   (LightGBM's is with its own settings)
        nested = parameters.get("parameters")
        for settings in [parameters, dict(nested)] if isinstance(nested, dict) else [parameters]:
            given = settings.get("categorical_feature")
            if given:
                given = [given] if isinstance(given, str) else list(given)
                extra = [name for name, c in partners.items() if c in given and name not in given]
                settings["categorical_feature"] = given + extra
                if settings is not parameters:
                    parameters["parameters"] = settings
        variable.parameters = parameters


def _use_categories(srmi) -> None:
    """
    SRMI(categorical=, ordered=) and add_category(): they're categories in the
    models of the variables they predict, if those have a list of predictors.
    LightGBM, XGBoost and CatBoost are told which are, and the last two which
    other predictors are text (LightGBM finds those itself). For the others, see
    Variable.categories_as_indicators() and categories_as_ranks().
    """
    categories = {}
    if getattr(srmi, "categories", None):
        _check_categories(srmi)
        categories = {**srmi.categories, **_others_categories(srmi)}
    schema = srmi.df.schema
    text = {c for c, dtype in schema.items() if dtype in _TEXT}
    for variable in srmi.variables:
        if categories:
            variable.categories = categories
        if not isinstance(variable.model, list) or variable.modeltype not in Variable._native_categories:
            continue
        #   (an ordered one is a number in these models)
        is_text = text if variable.modeltype != Variable.ModelType.LightGBM else {}
        unordered = [c for c in variable.model if (categories[c] is None if c in categories else c in is_text)]
        if unordered:
            declared = [c for c in variable.declared_categories() if c not in variable.model]
            variable.parameters = _apply_categorical_feature(
                variable.modeltype, variable.parameters or {}, unordered, variable.model + declared
            )


def _check_categories(srmi) -> None:
    """They're in the data, and an ordered one doesn't have values without a place in the order."""
    schema = srmi.df.schema
    if unknown := [name for name in srmi.categories if name not in schema]:
        _fail(unknown[0], "it's in categorical= or ordered=, but it isn't in the data")
    no_values = {v.impute_var: getattr(v, "no_value", None) for v in srmi.variables}
    for name, order in srmi.categories.items():
        if not order:
            continue
        column = srmi.df[name]
        found = (column.cast(pl.String) if column.dtype in _TEXT else column).unique().drop_nulls().to_list()
        if unlisted := set(found) - {*order, no_values.get(name)}:
            srmi._warn(
                f"{name} has values that aren't in ordered=: {sorted(unlisted, key=str)[:10]}. As a predictor, "
                "they're below the lowest one"
            )


def _others_categories(srmi) -> dict:
    """The columns that are someone else's value of a category: a partner's, or the other one's in a pair."""
    found = {}
    for column, source in getattr(srmi, "partner_columns", {}).items():
        if source in srmi.categories:
            found[column] = srmi.categories[source]
    for name, group in srmi.groups.items():
        sources = [source for source in group.sources if source in srmi.categories]
        if not sources:
            continue
        #   With one other member, the "sum" over the others is that member's value
        n_others = nw.from_native(srmi.df).lazy().select(nw.col(group.n_name(name)).max()).collect().item()
        for source in sources:
            categories = srmi.categories[source]
            if n_others is None or n_others <= 1:
                found[group.others_name(name, source)] = categories
            if categories is None and (group.total or (n_others or 0) > 1):
                _fail(
                    source,
                    f"it's a category, and the group {name!r} adds up its members' values. Take it out of sources=, "
                    "or use a True/False variable for the category that matters",
                )
    return found


def with_group_index(df, groups: dict):
    """The columns that identify each group's rows (part of what with_features() adds)."""
    df = nw.from_native(df)
    for name, group in groups.items():
        df = df.with_columns(group.index_exprs(name))
    return df.to_native()


def _settings(srmi, settings: dict) -> dict:
    defaults = srmi.defaults
    return {
        "model": list(defaults.predictors),
        "modeltype": defaults.modeltype or Variable.ModelType.LightGBM,
        #   (None: SRMI.AddVariable uses the defaults' for the same modeltype)
        "parameters": defaults.parameters if settings.get("modeltype") is None else None,
        **settings,
    }


def _append(srmi, variables: dict[str, list[Variable]], before: str | None, everything: bool) -> None:
    """Add the variables at the end, or just before one that was already added."""
    names = [v.impute_var for v in srmi.variables]
    at = names.index(before) if before in names else len(names)
    added_at = srmi.added.index(before) if before is not None else len(srmi.added)
    srmi.added[added_at:added_at] = variables
    for name, made in variables.items():
        for variable in made:
            #   (its own name is another one, if it's a step in imputing this)
            variable.question = name
            #   Its model is filled in by finish(), once everything's been added
            variable.predict_from_everything = everything
            srmi.AddVariable(variable)
            srmi.variables.insert(at, srmi.variables.pop())
            at += 1


def _check(srmi, names: list[str], unit: str | None, before: str | None) -> None:
    problem = None
    if again := [name for name in names if name in srmi.added]:
        problem = f"{again[0]} was already added"
    elif early := [
        (name, other) for other, asked in srmi.universes.items() for name in names if _uses(srmi.df, asked, name)
    ]:
        problem = f"{early[0][1]}'s universe uses {early[0][0]}, so {early[0][0]} has to be added before it"
    elif before is not None and before not in srmi.added:
        problem = f"before={before!r} hasn't been added"
    elif unit is not None and unit not in srmi.groups:
        problem = f"unit={unit!r} isn't in SRMI(groups=...)"
    if problem:
        _fail(names[-1], problem)


def _fail(name: str, problem: str) -> None:
    logger.error(f"{name}: {problem}")
    raise ValueError(f"{name}: {problem}")


def _uses(df, universe, name: str) -> bool:
    """Whether a universe (a column's name or an expression) uses this column."""
    if universe is None or isinstance(universe, str):
        return universe == name
    df = nw.from_native(df).lazy()
    if name not in df.collect_schema().names():
        return False
    try:
        apply_expr(df.drop(name), "select", universe.alias("___universe___")).collect_schema()
    except Exception:
        return True
    return False


def _split_universe(srmi, name: str, universe, before: str | None):
    """
    A universe as (the y/n being imputed that it depends on, the rest of it).

    The y/n changes as it's imputed, so it's the Variable's parent. The rest
    doesn't, so it's worked out once: the universe if that y/n is a "yes".
    For any other condition on imputed variables, the parent is a column with
    the condition itself (_changing_universe()).
    """
    if universe is None:
        return None, None
    df = nw.from_native(srmi.df)
    schema = df.collect_schema()
    parents = {v.impute_var: getattr(v, "parent", None) for v in srmi.variables}
    if isinstance(universe, str):
        if universe not in schema.names():
            _fail(name, f"universe={universe!r} has to be added first, or be a column in the data")
        if schema[universe] != nw.Boolean:
            _fail(name, f"universe={universe!r} has to be True/False. Use an expression, such as pl.col({universe!r}) == 1")
        parent, rest = universe, None
    else:
        imputed = [v for v in parents if not v.startswith("___") and _uses(df, universe, v)]
        if not imputed:
            return None, universe

        def chain(var: str) -> list[str]:
            above = []
            while var is not None and var not in above:
                above.append(var)
                var = parents.get(var)
            return above

        def asked(no: str | None = None):
            """Who's in the universe if everyone's a "yes", except to `no`."""
            fixed = df.with_columns(*[nw.lit(v != no).alias(v) for v in imputed])
            column = apply_expr(fixed, "select", universe.alias("___asked___"))["___asked___"]
            return column.fill_null(False) if column.dtype == nw.Boolean else None

        #   The lowest one in a chain: a "yes" means the ones above it are too
        parent = next((v for v in imputed if set(imputed) <= set(chain(v))), None)
        yes_nos = all(schema[v] == nw.Boolean for v in imputed)
        rest = asked() if parent is not None and yes_nos else None
        if rest is None or asked(no=parent).any():
            if before is not None and (late := [v for v in imputed if v in srmi.added[srmi.added.index(before) :]]):
                _fail(name, f"before={before!r} puts it ahead of {late[0]!r}, which its universe uses")
            return _changing_universe(srmi, name, universe, imputed), None
        rest = None if rest.all() else rest
    if before is not None and parent in srmi.added[srmi.added.index(before) :]:
        _fail(name, f"before={before!r} puts it ahead of {parent!r}, which its universe uses")
    return parent, rest


def _changing_universe(srmi, name: str, universe, imputed: list[str]) -> str:
    """
    A column with a universe that uses imputed variables, such as
    pl.col("renter") & ~pl.col("public_housing"). It's worked out again just
    before each imputation of name (SRMI._set_universe()), and is missing where
    it isn't known yet.
    """
    column = _universe_column(name)
    df = apply_expr(nw.from_native(srmi.df), "with_columns", universe.alias(column))
    if df.collect_schema()[column] != nw.Boolean:
        _fail(name, "its universe has to be True/False")
    not_yet = nw.any_horizontal(*[nw.col(v).is_null() for v in imputed], ignore_nulls=True)
    df = df.with_columns(nw.when(nw.col(column).is_null() & ~not_yet).then(nw.lit(False)).otherwise(nw.col(column)).alias(column))
    srmi.df = df.to_native()

    #   What's the same for everyone it's asked of can't help predict it
    before = list(dict.fromkeys([*imputed, *(a for v in imputed for a in srmi._universe_ancestors(v))]))
    inside = df.lazy().filter(nw.col(column)).select(before).collect()
    same = [v for v in before if inside[v].drop_nulls().n_unique() <= 1]
    srmi.universe_uses[column] = dict(all=imputed, same=same)
    srmi.universe_steps[column] = universe
    return column


def _with_columns(srmi, columns: dict):
    """srmi.df with each expression as a temporary column. None: everyone for the universe, else nobody."""
    df = nw.from_native(srmi.df)
    for name, expr in {**columns, "___all_missing___": srmi.defaults.missing}.items():
        expr = nw.lit(name == "___universe___") if expr is None else expr
        df = apply_expr(df, "with_columns", expr.alias(name))
        if name != "___value___":
            df = df.with_columns(nw.col(name).fill_null(False))
    return df


def _outside(parent: str | None) -> nw.Expr:
    """Not in the universe, or its y/n is "no"."""
    outside = ~nw.col("___universe___")
    return outside if parent is None else outside | ~nw.col(parent).fill_null(True)


def _cleared(srmi, parent: str | None, unit: str | None) -> nw.Expr:
    """Missing for a reason that isn't its own: every variable is (Defaults.missing), or the parent is."""
    cleared = nw.col("___all_missing___")
    if unit is not None:
        #   For the one who answered for the group
        group = srmi.groups[unit]
        answered = (cleared & group.representative.fill_null(False)).cast(nw.Int64)
        cleared = answered.max().over(*group.index_columns(unit)) == 1
    return cleared if parent is None else cleared | nw.col(parent).is_null()


#   Who's asked is kept as a column until the run is done: a polars universe
#       can't be combined with the narwhals conditions SRMI adds to it


def _universe_column(name: str) -> str:
    return f"___asked_{name}___"


def _asked(name: str, universe) -> list[nw.Expr]:
    return [] if universe is None else [nw.col("___universe___").alias(_universe_column(name))]


def _sample(name: str, universe) -> Variable.Sample | None:
    return None if universe is None else Variable.Sample(Where=nw.col(_universe_column(name)))


def _drop_after_run(srmi, variables: list[Variable], name: str) -> None:
    if _universe_column(name) not in nw.from_native(srmi.df).collect_schema().names():
        return
    variables[-1].transforms.post_finalize.append(
        Variable.PrePost.Function(unit_groups._drop_columns, parameters={"columns": [_universe_column(name)]})
    )
