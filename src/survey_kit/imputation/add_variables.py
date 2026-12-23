"""
SRMI.add() and SRMI.add_two_part(): what's missing and who each variable
applies to, worked out on srmi.df, and its Variable added to srmi.variables.
"""

from __future__ import annotations

import narwhals as nw

from .. import logger
from ..utilities.dataframe import apply_expr
from . import groups as unit_groups
from .variable import Variable

_TEMPORARY = ["___value___", "___missing___", "___universe___", "___all_missing___"]


def add(srmi, name, value, missing, universe, parent, unit, no_value, first_alone, before, settings) -> None:
    _check(srmi, [name], parent, unit, before)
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


def add_two_part(
    srmi, name, yn_var, value, yn, missing, yn_missing, universe, parent, unit, shared, first_alone, before, settings
) -> None:
    _check(srmi, [yn_var, name], parent, unit, before)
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
    _drop_after_run(amounts, name, universe)
    _append(srmi, {yn_var: yns, name: amounts}, before, everything="model" not in settings)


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
    if srmi.groups:
        #   Again, from the data as it is now
        unit_groups.validate(srmi.df, srmi.groups)
        srmi.df = unit_groups.with_features(srmi.df, srmi.groups)
    imputed = [v.impute_var for v in srmi.variables if not v.impute_var.startswith("___")]
    model = list(dict.fromkeys(srmi.defaults.predictors + srmi.added + imputed))
    for name, group in srmi.groups.items():
        model.append(group.n_name(name))
        for source in group.sources:
            model.extend(group.feature_names(name, source))
    for variable in srmi.variables:
        if getattr(variable, "predict_from_everything", False):
            variable.model = list(model)
            variable.exclude_variables_from_models(df=srmi.df)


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


def _check(srmi, names: list[str], parent: str | None, unit: str | None, before: str | None) -> None:
    problem = None
    if again := [name for name in names if name in srmi.added]:
        problem = f"{again[0]} was already added"
    elif parent is not None and parent not in srmi.df.columns:
        problem = f"parent={parent!r} has to be added first"
    elif before is not None and before not in srmi.added:
        problem = f"before={before!r} hasn't been added"
    elif parent is not None and before is not None and parent in srmi.added[srmi.added.index(before):]:
        problem = f"before={before!r} puts it ahead of its parent {parent!r}"
    elif unit is not None and unit not in srmi.groups:
        problem = f"unit={unit!r} isn't in SRMI(groups=...)"
    if problem:
        logger.error(f"{names[-1]}: {problem}")
        raise ValueError(f"{names[-1]}: {problem}")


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
    """Not asked: outside the universe, or the parent is "no"."""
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
