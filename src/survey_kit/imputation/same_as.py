"""
SRMI.add(same_as=): a variable whose answer is often the same as another one,
such as an occupation at another time.

One Variable becomes three, for the people whose answer is missing:
    alone     those missing both, when the other one is imputed after this one:
              the usual model, without the other answer as a predictor
    same      is it the same as the other answer? True copies it
    full      everyone who's still missing: the usual model, fit to everyone
              who answered. Whether it was the same is a predictor (and the
              other answer, unless it's a category's forest), and people
              without another answer are a category or a group of their own.
              If it wasn't the same, it's never given the other answer again

same is fit to the people who reported both, never to an imputed answer: how
often those are the same depends on how they were imputed.

If the other answer is imputed as well, but after this one, then people missing
both are in alone. Otherwise, with same_as= on both, each would copy the
other's last draw in every iteration.
"""

from __future__ import annotations

from copy import deepcopy

import narwhals as nw

from .. import logger
from .groups import _drop_columns
from .utilities.group_sets import as_given, group_columns, group_sets
from .utilities.leaf_donor_matching import AVOID
from .variable import Variable

_TEXT = (nw.String, nw.Categorical, nw.Enum)


def _columns(name: str) -> dict[str, str]:
    #   compared: reported both. can_compare: missing, and the other answer can be used if there is one.
    #       has_other: can_compare, and there is one now. other: its value, which a model may need as a rank
    return {
        key: f"___{name}_{key}___" for key in ("same", "compared", "missing", "can_compare", "has_other", "other")
    }


def split(srmi, variable: Variable, other: str, y_n: dict) -> list[Variable]:
    """[alone, same, full] from the Variable add() made. y_n: the settings of the model for same."""
    name = variable.impute_var
    df = nw.from_native(srmi.df)
    column = _columns(name)
    is_missing, has_other = nw.col(column["missing"]), nw.col(column["has_other"])
    compared, same = nw.col(column["compared"]), nw.col(column["same"]).fill_null(False)
    #   (filled in by prepare(), once it's known what else is imputed and when)
    srmi.df = df.with_columns(
        nw.lit(None, dtype=nw.Boolean).alias(column["same"]),
        nw.col(other).alias(column["other"]),
        *(nw.lit(False).alias(column[key]) for key in column if key not in ("same", "other")),
    ).to_native()

    base = variable.sample.Where

    def where(who: nw.Expr) -> nw.Expr:
        return who if base is None else base & who

    sets = group_sets((variable.parameters or {}).get("group_levels"))
    grouped = group_columns(sets)
    with_other = [levels for levels in sets if other in levels]
    from_other = list(dict.fromkeys([other, *group_columns(with_other)]))
    variable.within_unit = False

    #   (a regression can't have a missing predictor, so it leaves the other answer out for people without one)
    needs_other = variable.modeltype == Variable.ModelType.Regression
    in_full = is_missing & (has_other if needs_other else nw.col(column["can_compare"]))
    alone = deepcopy(variable)
    alone.sample = alone.sample.with_Where_impute(is_missing & ~in_full)
    alone.predictors = alone.predictors.with_exclude([*alone.predictors.exclude, *from_other])
    if with_other:
        alone.parameters = {
            **alone.parameters, "group_levels": as_given([levels for levels in sets if other not in levels])
        }  # fmt: skip
    alone.transforms.pre.insert(0, Variable.PrePost.Function(_with_has_other, parameters={}))
    alone.transforms.post = []
    alone.transforms.post_finalize = []

    copy_it = (
        nw.when(is_missing & has_other & same)
        .then(_as(other, df.collect_schema()[name]))
        .otherwise(nw.col(name))
        .alias(name)
    )
    y_n = Variable(
        column["same"],
        parent=variable.parent,
        unit=variable.unit,
        within_unit=False,
        sample=Variable.Sample(where(compared | (is_missing & has_other)), Where_impute=is_missing & has_other),
        #   (never its own current value: it's the last draw for the recipients)
        predictors=Variable.Predictors(exclude=[name]),
        transforms=Variable.Transforms(post=copy_it),
        **y_n,
    )
    y_n.group_refresh = [name]
    y_n.also_predict_from = from_other
    y_n.same_as = [name, other]

    full = deepcopy(variable)
    full.sample = full.sample.with_Where_impute(in_full & ~(has_other & same))
    if needs_other:
        full.sample = full.sample.with_Where(where(compared | in_full))
    full.transforms.pre = []
    full.also_predict_from = [column["same"], *(c for c in [other] if c not in grouped)]
    if full.modeltype in (Variable.ModelType.Multinomial, Variable.ModelType.OrderedCategorical):
        #   The usual forest, and whether it was the same. The other answer
        #       itself is nearly always the same as this one, so the trees
        #       would only sort people by it, one category at a time: 5 times
        #       slower for occupation in the CPS, and no better for the people
        #       who changed
        full.also_predict_from = [column["same"]]
        full.predictors = full.predictors.with_exclude([*full.predictors.exclude, other])
        #   Someone who changed can't be given the answer they changed from
        full.parameters = {**full.parameters, AVOID: column["other"]}
    full.transforms.post_finalize.append(
        Variable.PrePost.Function(_drop_columns, parameters={"columns": list(column.values())})
    )
    return [alone, y_n, full]


def check(srmi, name: str, dtype, other: str) -> str | None:
    """What's wrong with same_as=, if anything."""
    schema = nw.from_native(srmi.df).collect_schema()
    if other == name:
        return "same_as= has to be another column"
    if other not in schema:
        return f"same_as={other!r} isn't in the data"
    if _kind(schema[other]) != _kind(dtype):
        return f"it's {dtype}, and same_as={other!r} is {schema[other]}, so they can't be the same"
    return None


def prepare(srmi) -> None:
    """In run(): who can be compared, from what was reported, and which other answers are imputed first."""
    imputed = [v.impute_var for v in srmi.variables]
    no_values = {v.impute_var: v.no_value for v in srmi.variables if _has_universe(v)}
    for i, variable in enumerate(srmi.variables):
        if not getattr(variable, "same_as", None):
            continue
        name, other = variable.same_as
        column = _columns(name)
        outside = [no_values[c] for c in dict.fromkeys([name, other]) if no_values.get(c) is not None]
        alone = srmi.variables[i - 1]
        alone.transforms.pre[
            next(j for j, f in enumerate(alone.transforms.pre) if _is_has_other(f))
        ].parameters = {"name": name, "other": other, "outside": outside}

        df = nw.from_native(srmi.df)
        dtype = df.collect_schema()[name]
        known = _answered(name, outside) & _answered(other, outside)
        #   (imputed after this one: not in time for those missing both)
        in_time = other not in imputed[i:]
        df = df.with_columns(
            known.alias(column["compared"]),
            nw.col(name).is_null().alias(column["missing"]),
            (nw.col(name).is_null() & (nw.lit(in_time) | ~nw.col(other).is_null())).alias(column["can_compare"]),
            nw.when(known).then(_as(other, dtype) == _own(name, dtype)).alias(column["same"]),
        )
        share = df.lazy().select(nw.col(column["same"]).mean()).collect().item()
        if share is None or share in (0, 1):
            problem = {None: "nobody reported both", 0: "nobody's are the same", 1: "everyone's are the same"}[share]
            message = f"{name}: same_as={other!r} needs people who reported both, some the same and some not, and {problem}"
            logger.error(message)
            raise ValueError(message)
        srmi.df = df.to_native()


def _has_universe(variable: Variable) -> bool:
    return getattr(variable, "has_universe", variable.parent is not None)


def _is_has_other(function) -> bool:
    return isinstance(function, Variable.PrePost.Function) and function.delegate.__name__ == _with_has_other.__name__


def _with_has_other(df, name: str, other: str, outside: list):
    """Before each imputation: who has another answer, from the values now."""
    column = _columns(name)
    return (
        nw.from_native(df)
        .with_columns(
            (nw.col(column["can_compare"]) & _answered(other, outside)).alias(column["has_other"]),
            nw.col(other).alias(column["other"]),
        )
        .to_native()
    )


def _answered(other: str, outside: list) -> nw.Expr:
    known = ~nw.col(other).is_null()
    if not outside:
        return known
    value = nw.col(other).cast(nw.String) if isinstance(outside[0], str) else nw.col(other)
    return known & ~value.is_in(outside).fill_null(False)


def _kind(dtype) -> str:
    return "text" if dtype in _TEXT else "number" if dtype.is_numeric() else str(dtype)


def _own(name: str, dtype) -> nw.Expr:
    return nw.col(name).cast(nw.String) if dtype in _TEXT else nw.col(name)


def _as(other: str, dtype) -> nw.Expr:
    return nw.col(other).cast(nw.String if dtype in _TEXT else dtype)
