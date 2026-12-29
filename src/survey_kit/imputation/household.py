"""
SRMI.Household: who lives together, described once. SRMI(household=...) makes
the partner's and other members' columns and the groups; Household.columns()
gives their names, to put in the models you want them in.
"""

from __future__ import annotations

import narwhals as nw
import polars as pl

from .. import logger
from .groups import Group


class Household:
    """
    Who lives together, for SRMI(household=...).

    It makes columns to predict with, which you add to the models you want:

    - sp_{name}, the partner's value, and no_partner, True for people without
      one. Their sp_{name} is missing, which LightGBM can use as it is. For
      models that can't, set missing_value=0
    - unit_{name}, about the other household members

    Partners' answers to everything you impute help to predict each other's, as
    they're related in nearly everything. By default they're in every model (in
    a regression, only the partner's answer to the same question), and the other
    household members' answers are in the model for the same question. Leave one
    out with add(others=False). These columns are only made while a model uses
    them, so they aren't in the completed data.

    The columns you ask for here are in the data, and those from imputed answers
    are kept up to date as they're imputed. They're only in the models you put
    them in: partner_columns(), unit_columns(), or columns() for both, give you
    the names. Each takes the original variables' names, or nothing for all of
    them.

    Parameters
    ----------
    unit : str
        The household's id.
    line : str, optional
        The person's number within the household. Needed with partner=.
    partner : str, optional
        Their partner's number: 0 or missing for none. By default no partners.
    head : expression, optional
        The one person in each household whose row holds its answers, e.g.
        pl.col("line") == 1. Needed for add(unit="hh").
    partner_characteristics : list[str], optional
        Variables you don't impute, such as age, to make the partner's value of.
    partner_answers : list[str], optional
        Variables you do impute, to make the partner's value of. For a
        True/False variable it's 1 or 0. By default None, to use all of
        them, as above. With a list, it's only those, in the models you put
        them in. [] is for none.
    others : dict[str, polars expression], optional
        A name, and a summary of everyone else in the household, e.g.
        {"children": (pl.col("age") < 18).sum()} for unit_children. For
        someone who lives alone, sums and counts are 0, and a max or mean is
        missing (or missing_value). Of variables you don't impute.
    others_answers : list[str], optional
        Variables you do impute, to make the total over the other household
        members of. (For a True/False variable, how many are True.) By
        default None, to use each one for the same question, as above. With a
        list, it's only those, in the models you put them in. [] is for none.
    partner_prefix, unit_prefix : str, optional
        What the new names start with. By default "sp_" and "unit_".
    missing_value : float, optional
        Use this, e.g. 0, for people without a partner (or anyone else in the
        household), for models that can't have missing predictors, such as
        regressions. no_partner then tells them apart from partners with a real
        0. Text stays missing. By default None, to leave it missing.

    The groups are called "hh" and "couple", as in unit="hh" and shared="couple".

    Examples
    --------
    >>> people = SRMI.Household(
    ...     unit="h_seq",
    ...     line="line",
    ...     partner="spouse",
    ...     partner_characteristics=["age", "education"],
    ...     partner_answers=["earnings"],
    ...     others={"children": (pl.col("age") < 18).sum()},
    ... )
    >>> people.columns()
    ['sp_age', 'sp_education', 'sp_earnings', 'no_partner', 'unit_children']
    >>> people.columns("age")
    ['sp_age', 'no_partner', 'unit_children']

    In every model:

    >>> srmi = SRMI(df, predictors=["age", "education", *people.columns()], household=people)

    Or in one:

    >>> srmi.add("hours", model=["age", *people.columns("age")])
    """

    def __init__(
        self,
        unit: str,
        line: str | None = None,
        partner: str | None = None,
        head=None,
        partner_characteristics: list[str] | None = None,
        partner_answers: list[str] | None = None,
        others: dict[str, pl.Expr] | None = None,
        others_answers: list[str] | None = None,
        partner_prefix: str = "sp_",
        unit_prefix: str = "unit_",
        missing_value: float | None = None,
    ):
        if not partner_prefix or not unit_prefix or partner_prefix == unit_prefix:
            _fail("partner_prefix= and unit_prefix= have to be different, and not empty")
        if partner is not None and line is None:
            _fail("partner= needs line=, the person's number within the household")
        if partner is None and (partner_answers or partner_characteristics):
            _fail("partner_characteristics= and partner_answers= need partner=, their partner's number")
        self.unit = unit
        self.line = line
        self.partner = partner
        self.head = head
        self.others = others or {}
        self.partner_characteristics = partner_characteristics or []
        #   Without a list, everything that's imputed
        self.all_partner_answers = partner_answers is None
        self.all_others_answers = others_answers is None
        self.partner_answers = partner_answers or []
        self.others_answers = others_answers or []
        self.partner_prefix = partner_prefix
        self.unit_prefix = unit_prefix
        self.missing_value = missing_value
        #   {new column: the variables it's from}
        self._partner = {partner_prefix + name: [name] for name in self.partner_characteristics + self.partner_answers}
        self._others = {unit_prefix + name: _polars(e).meta.root_names() for name, e in self.others.items()}
        self._others.update({unit_prefix + name: [name] for name in self.others_answers})
        for a, b, one, two in [
            (self.partner_characteristics, self.partner_answers, "partner_characteristics", "partner_answers"),
            (self.others, self.others_answers, "others", "others_answers"),
        ]:
            if both := [name for name in a if name in b]:
                _fail(f"{both} can't be in both {one}= and {two}=")

    def columns(self, *variables: str) -> list[str]:
        """The partner's and other members' columns from these variables, or all of them."""
        known = {name for used in [*self._partner.values(), *self._others.values()] for name in used}
        if unknown := [name for name in variables if name not in known]:
            _fail(f"{unknown} not in partner_characteristics=, partner_answers=, others= or others_answers=")
        return [*self.partner_columns(*variables), *self.unit_columns(*variables)]

    def partner_columns(self, *variables: str) -> list[str]:
        """The partner's columns from these variables, or all of them, and no_partner."""
        found = _from(self._partner, variables)
        return [*found, NO_PARTNER] if found or (self.partner and not variables) else []

    def unit_columns(self, *variables: str) -> list[str]:
        """The other household members' columns from these variables, or all of them."""
        return _from(self._others, variables)

    def groups(self) -> dict[str, Group]:
        """The groups for SRMI: hh, and couple if there are partners."""
        head = self.head
        if isinstance(head, pl.Expr):
            head = nw.col(_HEAD)
        hh = Group(
            index=self.unit,
            sources=self.others_answers,
            representative=head,
            prefix=self.unit_prefix,
            in_every_model=False,
        )
        hh.automatic = self.all_others_answers
        out = {"hh": hh}
        if self.partner is not None:
            out["couple"] = Group.pairs(
                unit=self.unit,
                line=self.line,
                pointer=self.partner,
                sources=self.partner_answers,
                prefix=self.partner_prefix,
                alone_value=self.missing_value,
                in_every_model=self.all_partner_answers,
            )
            out["couple"].automatic = self.all_partner_answers
        return out

    def add_to(self, df: pl.DataFrame) -> pl.DataFrame:
        """df with the new columns, other than those from imputed answers (the groups make them)."""
        self._check(df)
        if isinstance(self.head, pl.Expr):
            df = df.with_columns(self.head.alias(_HEAD))
        if self.partner is not None:
            df = self._add_partner(df)
        return self._add_others(df) if self.others else df

    def _check(self, df: pl.DataFrame) -> None:
        needed = [self.unit, self.line, self.partner, *self.partner_characteristics]
        if missing := [c for c in needed if c is not None and c not in df.columns]:
            _fail(f"{missing} not in the data")
        if taken := [name for name in self.columns() if name in df.columns]:
            _fail(f"{taken} already in the data. Rename or drop them, or set partner_prefix= or unit_prefix=")
        if self.partner is not None and df.select(self.unit, self.line).is_duplicated().any():
            _fail(f"more than one person has the same {self.unit} and {self.line}, so partners can't be matched")

    def _add_partner(self, df: pl.DataFrame) -> pl.DataFrame:
        names = {self.partner_prefix + c: c for c in self.partner_characteristics}
        #   Only if each names the other, as for the couple's imputed answers
        theirs = df.filter(pl.col(self.partner) > 0).select(
            self.unit,
            pl.col(self.partner).alias(self.line),
            pl.col(self.line).alias(self.partner),
            pl.lit(True).alias(_FOUND),
            *[pl.col(c).alias(name) for name, c in names.items()],
        )
        types = {c: df.schema[c] for c in (self.line, self.partner)}
        theirs = theirs.cast(types)
        df = df.join(theirs, on=[self.unit, self.line, self.partner], how="left", maintain_order="left")
        if df[_FOUND].null_count() == df.height:
            _fail(f"no partners found: no two people's {self.partner} are each other's {self.line}")
        none = pl.col(_FOUND).is_null()
        return df.with_columns(*self._filled(df, list(names), none), none.alias(NO_PARTNER)).drop(_FOUND)

    def _add_others(self, df: pl.DataFrame) -> pl.DataFrame:
        summaries = [e.alias(self.unit_prefix + name) for name, e in self.others.items()]
        names = [self.unit_prefix + name for name in self.others]
        df = df.with_row_index(_ROW)
        pairs = (
            df.lazy()
            .select(pl.col(_ROW).alias(_ME), self.unit)
            .join(df.lazy(), on=self.unit, maintain_order="left_right")
            .filter(pl.col(_ME) != pl.col(_ROW))
        )
        found = pairs.group_by(_ME).agg(summaries).collect()
        for given, name in zip(self.others, names):
            if isinstance(found.schema[name], pl.List):
                _fail(f"others={{{given!r}: ...}} has to be one value, such as a sum(), max() or any()")
        #   For people who live alone: the summary of nobody
        nobody = df.clear().select(summaries).cast({n: found.schema[n] for n in names})
        nobody = nobody if nobody.height else nobody.clear(1)
        df = df.join(found, left_on=_ROW, right_on=_ME, how="left", maintain_order="left")
        alone = pl.len().over(self.unit) == 1
        fill = [pl.when(alone).then(pl.lit(nobody[n][0], found.schema[n])).otherwise(n).alias(n) for n in names]
        df = df.with_columns(fill).drop(_ROW)
        return df.with_columns(self._filled(df, names, alone))

    def _filled(self, df: pl.DataFrame, names: list[str], where: pl.Expr) -> list[pl.Expr]:
        """missing_value in these columns, where there's nobody to have one."""
        if self.missing_value is None:
            return []
        value = pl.lit(self.missing_value)
        return [
            pl.when(where & pl.col(name).is_null()).then(value.cast(df.schema[name])).otherwise(name).alias(name)
            for name in names
            if df.schema[name].is_numeric() or df.schema[name] == pl.Boolean
        ]


NO_PARTNER = "no_partner"
_HEAD = "___group_hh_head___"
_FOUND, _ROW, _ME = "___found___", "___row___", "___me___"


def _from(columns: dict[str, list[str]], variables: tuple[str, ...]) -> list[str]:
    return [name for name, used in columns.items() if not variables or set(used) & set(variables)]


def _polars(expr) -> pl.Expr:
    if not isinstance(expr, pl.Expr):
        _fail(f"others= takes polars expressions, not {type(expr).__name__}")
    return expr


def _fail(message: str) -> None:
    logger.error(f"Household: {message}")
    raise ValueError(f"Household: {message}")
