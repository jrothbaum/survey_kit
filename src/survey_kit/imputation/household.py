"""
SRMI.Household: who lives together, described once. SRMI(household=...) makes
the partner's and other members' columns and the groups; Household.columns()
gives their names, to put in the models you want them in.
"""

from __future__ import annotations

import narwhals as nw
import polars as pl

from .. import logger
from ..utilities.dataframe import apply_expr, expression_kind
from ..utilities.inputs import list_input
from .groups import Group


class Household:
    """
    Who lives together, for SRMI(household=...).

    It makes columns to predict with:

    - sp_{name}, the partner's value, and no_partner, True for people without
      one. Their sp_{name} is missing, which LightGBM can use as it is. For
      models that can't, set missing_value=0
    - unit_{name}, about the other household members, or with summaries= the whole
      household

    You choose what goes in which models. Here, for every model that add() makes:
    partner_in_every_model=, household_in_every_model= and a summary with
    in_every_model=True. For only one variable's model, in add(): partner_variables=
    and household_variables=. Nothing else is in the models, except that the partner's
    answer to a question, and the total of the others', help to predict the same
    question: their hours, for your hours. (And with a partner's value, whether there
    is a partner, or with one of the household, how many others there are.)

    They can be variables you impute or not. Those that depend on imputed answers
    are kept up to date as they're imputed. The ones that are the answers
    themselves are only made while a model uses them, so they aren't in the
    completed data. The others are.

    For a model= of your own, partner_columns(), unit_columns(), or columns() for
    both, give you the names. Each takes the original variables' names, or nothing
    for all of them.

    The groups are called "hh" and "couple", as in unit="hh" and shared="couple".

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
    partner_in_every_model : list[str], optional
        Variables to have the partner's value of in every model, e.g.
        ["age", "earnings"]. For a True/False variable that's imputed it's 1
        or 0. An imputed one can't be text. By default None.
    household_in_every_model : list[str], optional
        Variables to have the total over the other household members of in
        every model, e.g. ["earnings"]. For a True/False variable, how many
        are True. By default None.
    summaries : dict[str, SRMI.Household.Summary], optional
        Other things to know about the household, by name. E.g.
        {"children": SRMI.Household.Summary(pl.col("age") < 18, "count",
        uses=["age"])} for unit_children. It's in the models of the
        variables that ask for it, with add(household_variables=["children"]),
        or in all of them with in_every_model=True.
    same_question : bool, optional
        Whether the partner's answer to a question, and the total of the
        others', help to predict the same question. By default True. For one
        variable, use add(same_question=False).
    partner_prefix, unit_prefix : str, optional
        What the new names start with. By default "sp_" and "unit_".
    missing_value : float, optional
        Use this, e.g. 0, for people without a partner (or anyone else in the
        household), for models that can't have missing predictors, such as
        regressions. no_partner then tells them apart from partners with a real
        0. Text stays missing. By default None, to leave it missing.

    Examples
    --------
    >>> people = SRMI.Household(
    ...     unit="household",
    ...     line="line",
    ...     partner="spouse",
    ...     partner_in_every_model=["age", "earnings"],
    ...     household_in_every_model=["earnings"],
    ...     summaries={
    ...         "children": SRMI.Household.Summary(
    ...             pl.col("age") < 18, "count", uses=["age"], in_every_model=True
    ...         ),
    ...         "full_time": SRMI.Household.Summary(pl.col("hours") >= 35, "count", uses=["hours"]),
    ...     },
    ... )
    >>> srmi = SRMI(df, predictors=["age", "education"], household=people)
    >>> srmi.add("earnings", partner_variables=["hours"], household_variables=["full_time"])
    >>> people.columns("age")
    ['sp_age', 'no_partner', 'unit_children']

    In a model of your own:

    >>> srmi.add("weeks", model=["age", *people.columns("age")])
    """

    class Summary:
        """
        Something about the household, for summaries=: a value for each person, and how
        to combine them.

        Parameters
        ----------
        expr : polars or narwhals expression
            A number or a True/False for each person, such as pl.col("age") < 18.
        combine : str
            "count" (how many are True), "sum", "mean", "max" or "min". People with a
            missing value aren't included.
        uses : list[str]
            All of the variables in it, imputed or not. It's made again after
            any of them is imputed.
        include_me : bool, optional
            By default True: it's about the whole household, and the same for everyone in
            it. (In the model of a variable it uses, it's only about the others, so that it
            doesn't give their own answer away.) False: always only about the others.
        in_every_model : bool, optional
            Put it in every variable's model. By default False: only in the
            ones that ask for it, with add(household_variables=).

        Examples
        --------
        >>> SRMI.Household.Summary(pl.col("age") < 18, "count", uses=["age"])
        >>> SRMI.Household.Summary(pl.col("hours"), "max", uses=["hours"], include_me=False)
        """

        COMBINE = ("count", "sum", "mean", "max", "min")

        def __init__(
            self, expr, combine: str, uses: list[str], include_me: bool = True, in_every_model: bool = False
        ):
            if expression_kind(expr) is None or isinstance(expr, (list, tuple)):
                _fail(f"Summary() takes a polars or narwhals expression, not a {type(expr).__name__}")
            if combine not in self.COMBINE:
                _fail(f"Summary()'s combine= has to be one of {', '.join(self.COMBINE)}, not {combine!r}")
            self.expr = expr
            self.combine = combine
            self.uses = list(dict.fromkeys(list_input(uses)))
            self.include_me = include_me
            self.in_every_model = in_every_model

        def each(self, df: pl.DataFrame, column: str) -> pl.Series:
            """Each person's value. It only sees the columns in uses=, so one that's left out is an error."""
            try:
                values = apply_expr(df.select(self.uses), "select", self.expr.alias(column))[column]
            except Exception as error:
                _fail(f"{column} can't be made from uses={self.uses}: {error}")
            boolean = values.dtype == pl.Boolean
            if values.len() != df.height or not (boolean or values.dtype.is_numeric()):
                _fail(f"{column} has to be a number or a True/False for each person. combine= is what adds them up")
            if self.combine == "count" and not boolean:
                _fail(f'{column}: "count" is how many are True, and this is {values.dtype}. Use "sum" for a total')
            return values.cast(pl.Int64 if boolean or values.dtype.is_integer() else pl.Float64)

        def over(self, column: str, index: list[str], alone: float | None, without_me: bool = False) -> pl.Expr:
            """The household's, from each(). alone: what a missing one is, where nobody has a value."""
            mine = pl.col(column)
            without_me = without_me or not self.include_me
            n, total = mine.count().over(index), mine.sum().over(index)
            if without_me:
                n = n.cast(pl.Int64) - mine.is_not_null()
                total = pl.when(n > 0).then(total - mine.fill_null(0)).otherwise(0)
            if self.combine in ("count", "sum"):
                return total.alias(column)
            if self.combine == "mean":
                out = pl.when(n > 0).then(total / n)
            else:
                out, two = (mine.max(), mine.top_k(2).min()) if self.combine == "max" else (mine.min(), mine.bottom_k(2).max())
                out = out.over(index)
                if without_me:
                    #   The second one, for whoever has the first. (It's the same if two people have it)
                    out = pl.when(n > 0).then(pl.when(mine == out).then(two.over(index)).otherwise(out))
            return (out if alone is None else out.fill_null(alone)).alias(column)

    def __init__(
        self,
        unit: str,
        line: str | None = None,
        partner: str | None = None,
        head=None,
        partner_in_every_model: list[str] | None = None,
        household_in_every_model: list[str] | None = None,
        summaries: dict[str, Household.Summary] | None = None,
        same_question: bool = True,
        partner_prefix: str = "sp_",
        unit_prefix: str = "unit_",
        missing_value: float | None = None,
    ):
        if not partner_prefix or not unit_prefix or partner_prefix == unit_prefix:
            _fail("partner_prefix= and unit_prefix= have to be different, and not empty")
        if partner is not None and line is None:
            _fail("partner= needs line=, the person's number within the household")
        if partner is None and partner_in_every_model:
            _fail("partner_in_every_model= needs partner=, their partner's number")
        self.unit = unit
        self.line = line
        self.partner = partner
        self.head = head
        self.partner_in_every_model = list_input(partner_in_every_model)
        self.household_in_every_model = list_input(household_in_every_model)
        self.summaries = summaries or {}
        self.same_question = same_question
        for name, summary in self.summaries.items():
            if not isinstance(summary, Household.Summary):
                _fail(f"{name!r} in summaries= has to be SRMI.Household.Summary(expression, combine, uses=[...])")
        if both := [name for name in self.summaries if name in self.household_in_every_model]:
            _fail(f"{both} can't be in both household_in_every_model= and summaries=. Use in_every_model=True")
        self.partner_prefix = partner_prefix
        self.unit_prefix = unit_prefix
        self.missing_value = missing_value
        #   {new column: the variables it's from}
        self._partner = {partner_prefix + name: [name] for name in self.partner_in_every_model}
        self._others = {unit_prefix + name: [name] for name in self.household_in_every_model}
        self._others.update({unit_prefix + name: summary.uses for name, summary in self.summaries.items()})

    def columns(self, *variables: str) -> list[str]:
        """The partner's and other members' columns from these variables, or all of them."""
        known = {name for used in [*self._partner.values(), *self._others.values()] for name in used}
        if unknown := [name for name in variables if name not in known]:
            _fail(f"{unknown} not in partner_in_every_model=, household_in_every_model= or summaries=")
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
            representative=head,
            prefix=self.unit_prefix,
            in_every_model=False,
        )
        listed = [name for name, summary in self.summaries.items() if summary.in_every_model]
        hh.every_model = [*self.household_in_every_model, *listed]
        hh.summaries = {self.unit_prefix + name: summary for name, summary in self.summaries.items()}
        hh.summary_alone = self.missing_value
        out = {"hh": hh}
        if self.partner is not None:
            out["couple"] = Group.pairs(
                unit=self.unit,
                line=self.line,
                pointer=self.partner,
                prefix=self.partner_prefix,
                alone_value=self.missing_value,
                in_every_model=False,
            )
            out["couple"].every_model = self.partner_in_every_model
        for group in out.values():
            group.automatic = True
            group.same_question = self.same_question
        return out

    def add_to(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        df with the partner's values of the variables it has. (Those that are imputed,
        and everyone else's, are made later: see add_variables._household_variables().)
        """
        self._check(df)
        if isinstance(self.head, pl.Expr):
            df = df.with_columns(self.head.alias(_HEAD))
        if self.partner is not None:
            df = self.add_partner(df, [name for name in self.partner_in_every_model if name in df.columns])
        return df

    def _check(self, df: pl.DataFrame) -> None:
        needed = [self.unit, self.line, self.partner]
        if missing := [c for c in needed if c is not None and c not in df.columns]:
            _fail(f"{missing} not in the data")
        if taken := [name for name in self.columns() if name in df.columns]:
            _fail(f"{taken} already in the data. Rename or drop them, or set partner_prefix= or unit_prefix=")
        if self.partner is not None and df.select(self.unit, self.line).is_duplicated().any():
            _fail(f"more than one person has the same {self.unit} and {self.line}, so partners can't be matched")

    def add_partner(self, df: pl.DataFrame, variables: list[str]) -> pl.DataFrame:
        """df with the partner's values of these, and no_partner."""
        names = {self.partner_prefix + c: c for c in variables}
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
_FOUND = "___found___"


def _from(columns: dict[str, list[str]], variables: tuple[str, ...]) -> list[str]:
    return [name for name, used in columns.items() if not variables or set(used) & set(variables)]


def _fail(message: str) -> None:
    logger.error(f"Household: {message}")
    raise ValueError(f"Household: {message}")
