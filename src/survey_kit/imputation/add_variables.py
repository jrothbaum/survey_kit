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
from . import groups as unit_groups
from .variable import Variable

_TEMPORARY = ["___value___", "___missing___", "___universe___", "___all_missing___"]


@contextmanager
def unchanged_if_it_fails(srmi):
    """After a mistake, the SRMI is as it was, so the variable can be added again."""
    before = (srmi.df, list(srmi.variables), list(srmi.added), dict(srmi.universes))
    try:
        yield
    except Exception:
        srmi.df, srmi.variables, srmi.added, srmi.universes = before
        raise


def add(srmi, name, value, missing, universe, unit, no_value, first_alone, before, settings) -> None:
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
    if no_value is None:
        dtype = df.collect_schema()["___value___"]
        if dtype != nw.Boolean and not dtype.is_numeric():
            raise ValueError(f"{name} is {dtype}: pass no_value=, what it is where it doesn't apply")
        no_value = False if dtype == nw.Boolean else 0
    srmi.df = (
        df.with_columns(
            nw.when(_outside(parent))
            .then(nw.lit(no_value))
            .when(_cleared(srmi, parent, unit) | nw.col("___missing___"))
            .then(None)
            .otherwise(nw.col("___value___"))
            .alias(name),
            *_asked(name, universe),
        )
        .drop(_TEMPORARY)
        .to_native()
    )
    variable = Variable(
        name,
        parent=parent,
        unit=unit,
        sample=_sample(name, universe),
        no_value=no_value,
        **_settings(srmi, settings),
    )
    _drop_after_run([variable], name, universe)
    variables = _split_first(srmi, variable) if first_alone else [variable]
    _append(srmi, {name: variables}, before, everything="model" not in settings)
    srmi.universes[name] = asked


def add_two_part(
    srmi, name, yn_var, value, yn, missing, yn_missing, universe, unit, shared, first_alone, before, transforms,
    settings,
) -> None:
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
    _drop_after_run(amounts, name, universe)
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
    if not srmi.added:
        return
    srmi.universes = {}
    _partner_categories(srmi)
    if srmi.groups:
        #   Again, from the data as it is now
        unit_groups.validate(srmi.df, srmi.groups)
        srmi.df = unit_groups.with_features(srmi.df, srmi.groups)
    imputed = [v.impute_var for v in srmi.variables if not v.impute_var.startswith("___")]
    model = list(dict.fromkeys(srmi.defaults.predictors + srmi.added + imputed))
    for name, group in srmi.groups.items():
        if not getattr(group, "in_every_model", True):
            continue
        model.append(group.n_name(name))
        for source in group.sources:
            model.extend(group.feature_names(name, source))
    for variable in srmi.variables:
        if getattr(variable, "predict_from_everything", False):
            variable.model = list(model)
            variable.exclude_variables_from_models(df=srmi.df)
    _check_household(srmi)


def _check_household(srmi) -> None:
    """
    Its columns are in a model, and not missing in a regression, which can't use
    missing values (people without a partner have them by default).
    """
    models = [(v, v.model if isinstance(v.model, list) else re.findall(r"\w+", v.model or "")) for v in srmi.variables]
    in_models = {name for _, model in models for name in model}
    if unused := [c for c in getattr(srmi, "household_columns", []) if c not in in_models and c != "no_partner"]:
        srmi._warn(f"household= made {unused}, which aren't in any model. Add them to predictors= or a model=")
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
    for made in variables.values():
        for variable in made:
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
    elif copied := [p for p, c in getattr(srmi, "partner_columns", {}).items() if c in names]:
        name = srmi.partner_columns[copied[0]]
        problem = (
            f"{name} is in partner_characteristics=, so {copied[0]} wouldn't change as it's imputed. "
            "Put it in partner_answers= instead"
        )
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
            _fail(
                name,
                f"its universe uses {', '.join(imputed)}, which {'is' if len(imputed) == 1 else 'are'} imputed. "
                "It can use one imputed y/n that has to be a yes, alone or with & and conditions on variables "
                "that aren't imputed. Other conditions on imputed variables aren't supported",
            )
        rest = None if rest.all() else rest
    if before is not None and parent in srmi.added[srmi.added.index(before) :]:
        _fail(name, f"before={before!r} puts it ahead of {parent!r}, which its universe uses")
    return parent, rest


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


def _drop_after_run(variables: list[Variable], name: str, universe) -> None:
    if universe is not None:
        variables[-1].transforms.post_finalize.append(
            Variable.PrePost.Function(
                unit_groups._drop_columns, parameters={"columns": [_universe_column(name)]}
            )
        )
