"""
Predictors that are categories with few people in many of them, such as
detailed occupations.

By chance, some small categories have more of any answer than others. The more
of them there are, the more of those differences a model finds, and it doesn't
know they're not real. The predictions are spread out too much, so people are
matched to donors who are less like them than they look, and the variable's
other relationships are too weak. In group_levels= each category's effect is
pulled toward the average instead, and by more the fewer people it has.

SRMI(auto_group_categoricals=) moves them to group_levels= by default. If it's
False, SRMI.pre_check() warns about them.
"""

from __future__ import annotations

import narwhals as nw
import polars as pl

_TEXT = (pl.String, pl.Categorical, pl.Enum)

#   Many small categories: at least this many with fewer than SMALL people, and this share of the people in them
SMALL = 100
MANY = 20
SHARE = 0.05


def many_small(srmi, categories: dict, models: list[tuple]) -> list[tuple]:
    """
    Parameters
    ----------
    categories : dict
        SRMI's categories: {column: None, or the order if it has one}. An
        ordered one is a number in most models, so it isn't checked.
    models : list[tuple]
        (Variable, its predictors) for each model to check.

    Returns
    -------
    list[tuple]
        (Variable, {predictor: how many of its categories are small}), for
        each model with any.
    """
    df = nw.from_native(srmi.df).lazy().collect().to_polars()
    text = {c for c, dtype in df.schema.items() if dtype in _TEXT}
    #   (the value of the people it wasn't asked of isn't one of its categories)
    no_values = {v.impute_var: getattr(v, "no_value", None) for v in srmi.variables}
    checked, out = {}, []
    for variable, predictors in models:
        declared = {*text, *variable.declared_categories()}
        found = {}
        for name in dict.fromkeys(predictors):
            is_category = categories[name] is None if name in categories else name in declared
            if name not in df.columns or not is_category:
                continue
            if name not in checked:
                checked[name] = _describe(df[name], no_values.get(name))
            if checked[name]:
                found[name] = checked[name]
        if found:
            out.append((variable, found))
    return out


def _describe(categories: pl.Series, no_value=None) -> str | None:
    """How many are small, if that's many of them."""
    known = categories.drop_nulls()
    if no_value is not None:
        known = known.filter(known != no_value)
    counts = known.value_counts()["count"]
    small = counts.filter(counts < SMALL)
    if len(small) < MANY or small.sum() < SHARE * counts.sum():
        return None
    return f"{len(small)} of {len(counts)} have fewer than {SMALL} people"
