"""
SRMI.validate(): hide answers that were reported, impute them, and compare the
imputations with what they were.

    hide_answers()   the SRMI's data without the hidden rows' answers
    Validation       the results
    estimate_table() estimates from the completed files against the reported ones

If the models are right, what a hidden person reported is one more draw from the
distribution that their imputations come from. So an estimate from the reported
answers is within

    mean(estimates) +- t(m - 1) * sqrt((1 + 1/m) * var(estimates))

95% of the time, over the m completed files. That's what coverage counts. Only
the hidden people's answers differ, so there's no sampling error in it.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import polars as pl
from scipy.stats import t as t_dist

from ... import logger
from ...serializable import Serializable
from ...utilities.dataframe import apply_expr
from ...utilities.random import RandomNumberGenerator
from .. import groups as unit_groups
from ..utilities.group_sets import group_sets

if TYPE_CHECKING:
    from ..srmi import SRMI

_ROW = "___rownumber"
_HIDDEN, _CLUSTER, _WEIGHT = "___hidden___", "___cluster___", "___weight___"
_TEXT = (pl.String, pl.Categorical, pl.Enum)

#   An estimate from fewer reported answers than this isn't in the tables
MIN_PEOPLE = 50
_MOST_CATEGORIES = 30
#   For the correlations: enough for any of them, without a very large table
_MOST_ROWS = 250_000
_PERCENTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
#   A potential issue: a bias of this many standard errors, or of this many and outside of its 95% interval
_LARGE_BIAS, _LARGE_MISS = 3, 2
#   How many of them to print
_ISSUES_SHOWN = 15


# ---------------------------------------------------------------------------
#   Hiding answers
# ---------------------------------------------------------------------------
def _fail(problem: str) -> None:
    logger.error(f"validate(): {problem}")
    raise ValueError(f"validate(): {problem}")


def _fail_differences(problem: str) -> None:
    logger.error(f"differences(): {problem}")
    raise ValueError(f"differences(): {problem}")


def _units(srmi: SRMI) -> list[str]:
    """The columns for the largest unit there is, e.g. the household. []: each row on its own."""
    index = srmi.bootstrap.index
    if index:
        return [index] if isinstance(index, str) else list(index)
    found = [
        (srmi.df.select(columns).n_unique(), columns)
        for name, group in srmi.groups.items()
        if set(columns := group.index_columns(name)) <= set(srmi.df.columns)
    ]
    return min(found, key=lambda f: f[0])[1] if found else []


def _numbered_units(srmi: SRMI) -> pl.Series:
    """Which unit each row is in, from 0."""
    units = _units(srmi)
    if not units:
        return pl.Series(np.arange(srmi.df.height))
    return srmi.df.select((pl.struct(units).rank("dense") - 1).cast(pl.Int64).alias(_CLUSTER))[_CLUSTER]


def _some_units(unit: pl.Series, share: float) -> pl.Series:
    """True for this share of the units."""
    n = unit.max() + 1
    chosen = np.zeros(n, dtype=bool)
    chosen[RandomNumberGenerator().permutation(n)[: max(1, round(n * share))]] = True
    return pl.Series(chosen[unit.to_numpy()])


def _true(df: pl.DataFrame, condition) -> pl.Series:
    """The condition for each row. Null: not known."""
    return nw.from_native(apply_expr(nw.from_native(df), "select", condition.alias("___is___"))).to_native()["___is___"]


def hide_answers(srmi: SRMI, hidden: pl.Series) -> dict[str, pl.Series]:
    """
    Blank the hidden rows' answers in srmi.df, for every variable it imputes
    that they were asked, as add() does for rows with missing=. Returns
    {variable: which rows had an answer, and don't now}.
    """
    before = srmi.df
    df = before
    known = {}
    for variable in srmi.variables:
        names = [variable.impute_var, *((variable.parameters or {}).get("donate_list") or [])]
        names = [n for n in names if n not in known and not n.startswith("___") and n in df.columns]
        if not names or not variable.sample.bimpute_if_missing:
            continue
        parent = getattr(variable, "parent", None)
        if parent in srmi.universe_steps:
            #   Who's asked depends on answers that may be blank now
            uses = [pl.col(v).is_null() for v in srmi.universe_uses[parent]["all"]]
            now = _true(df, srmi.universe_steps[parent].fill_null(False))
            df = df.with_columns(pl.when(pl.any_horizontal(uses)).then(None).otherwise(now).alias(parent))

        hide = hidden
        if variable.sample.Where is not None:
            hide = hide & _true(df, variable.sample.Where).fill_null(True)
        scored = hide
        if variable.unit is not None:
            #   One answer for the group, its representative's: scored once, and blank for everyone
            group = srmi.groups[variable.unit]
            index = group.index_columns(variable.unit)
            scored = hide & _true(df, group.representative.fill_null(False))
            hide = _with_index(df, {variable.unit: group}).select(index).with_columns(scored.alias(_HIDDEN))
            hide = hide.select(pl.col(_HIDDEN).any().over(index))[_HIDDEN]

        #   (not what would be replaced anyway)
        replaced = variable.sample.Where_impute_original
        replaced = _true(before, replaced).fill_null(False) if replaced is not None else pl.lit(False)
        for name in names:
            known[name] = before.select((scored & pl.col(name).is_not_null() & ~replaced).alias(name))[name]
        df = df.with_columns(pl.when(hide).then(None).otherwise(pl.col(name)).alias(name) for name in names)

    #   Columns made from who's missing: which of a couple comes first, and whether their amounts are the same
    for variable in srmi.variables:
        roles, name = getattr(variable, "roles", None), variable.impute_var
        if roles is None:
            continue
        df, group = _with_index(df, srmi.groups), roles["group"]
        if roles.get("alone"):
            df = unit_groups.first_missing(df, srmi.groups, group, name)
        else:
            df = unit_groups.pair_roles(df, srmi.groups, group, name, roles["where"])
    df = _with_index(df, srmi.groups)
    if srmi.groups and all(v in df.columns for g in srmi.groups.values() for v in g.sources):
        df = unit_groups.with_features(df, srmi.groups)
    srmi.df = df
    return known


def _with_index(df: pl.DataFrame, groups: dict) -> pl.DataFrame:
    exprs = [e for name, group in groups.items() for e in group.index_exprs(name)]
    return nw.from_native(df).with_columns(exprs).to_native() if exprs else df


def validate(
    srmi: SRMI, hide_share, hide_where, sample_share, n_implicates, n_iterations, path_model,
) -> Validation:  # fmt: skip
    """SRMI.validate()."""
    from ..srmi import _IS_VALIDATION

    if srmi.setup_complete:
        _fail("call it before run(), once you've added the variables")
    if not srmi.variables:
        _fail("there's nothing to impute yet: add the variables first")
    if hide_share is not None and hide_where is not None:
        _fail("pass hide_share= or hide_where=, not both")
    hide_share = 0.2 if hide_share is None and hide_where is None else hide_share
    for name, share, most in [("hide_share", hide_share, "less than 1"), ("sample_share", sample_share, "at most 1")]:
        if share is not None and not (0 < share < 1 or (share == 1 and name == "sample_share")):
            _fail(f"{name}={share} has to be above 0 and {most}")

    check = copy.copy(srmi)
    check.variables = copy.deepcopy(srmi.variables)
    check.added, check.implicates, check.warning_records = list(srmi.added), [], []
    for name in ("universes", "universe_uses", "universe_steps", "categories"):
        setattr(check, name, dict(getattr(srmi, name)))
    old = srmi.replication
    check.replication = type(old)(
        n_implicates=n_implicates or old.n_implicates,
        n_iterations=n_iterations or old.convergence or old.n_iterations,
        seed=old.seed,
    )
    check.parallel = copy.copy(srmi.parallel)
    check.storage = copy.copy(srmi.storage)
    path = path_model or srmi.storage.path_model.removesuffix(".srmi") + ".validation"
    check.storage.path_model = path.removesuffix(".srmi") + ".srmi"
    if check.storage.path_model == srmi.storage.path_model:
        _fail("path_model= has to be another folder than the SRMI's")

    unit = _numbered_units(check)
    if sample_share < 1:
        keep = _some_units(unit, sample_share)
        check.df = check.df.filter(keep).drop(_ROW).with_row_index(_ROW)
        unit = _numbered_units(check)
    if hide_where is None:
        hidden = _some_units(unit, hide_share)
    else:
        hide_where = pl.col(hide_where) if isinstance(hide_where, str) else hide_where
        hidden = _true(check.df, hide_where).fill_null(False)
        if hidden.dtype != pl.Boolean:
            _fail("hide_where= has to be True/False, such as pl.col('state') == 6")
    if not hidden.any() or hidden.all():
        _fail("hide_where= is true for " + ("everyone, so nobody's left to impute from" if hidden.any() else "nobody"))

    reported = check.df
    known = hide_answers(check, hidden)
    if not any(k.any() for k in known.values()):
        _fail("none of the rows it would hide have a reported answer")
    check._clear_validation()
    os.makedirs(check.storage.path_model)
    with open(f"{check.storage.path_model}/{_IS_VALIDATION}", "w", encoding="utf-8") as f:
        f.write("SRMI.validate() made this folder, and replaces it the next time\n")
    logger.info(f"validate(): hiding the answers of {hidden.sum():,} of {len(hidden):,} rows")
    kinds = {name: _kind(check, name) for name in known}
    skips = _skips(check)
    check.run()

    rows = pl.DataFrame({**known}).select(pl.any_horizontal(pl.all()).alias("any"))["any"]
    result = Validation(path_model=check.storage.path_model)
    result._srmi = check
    result.kinds, result.skips = kinds, {k: v for k, v in skips.items() if k in kinds}
    result.weight = check.defaults.weight or ""
    result.predictors, result.by, result.others = _related(check, kinds)
    result.df_known = pl.DataFrame({_ROW: reported[_ROW], _CLUSTER: unit, **known}).filter(rows)
    changed = [c for c in dict.fromkeys([*known, *result.by_columns()]) if c in reported.columns]
    result.df_reported = reported.select(_ROW, *changed).filter(rows)
    #   (predictors that change as others are imputed, such as a sum of them, can't be compared)
    a, b = result._reported(), next(result._completed())
    result.predictors = [p for p in result.predictors if a[p].cast(pl.Float64).equals(b[p].cast(pl.Float64))]
    result._score()
    result.save()
    return result


def _kind(srmi: SRMI, name: str) -> str:
    dtype = srmi.df.schema[name]
    if dtype == pl.Boolean:
        return "yes/no"
    if name not in srmi.categories:
        return "category" if dtype in _TEXT else "number"
    return "category" if srmi.categories[name] is None else "ordered"


def _skips(srmi: SRMI) -> dict:
    """What a number is for people who weren't asked, or had none: not part of its percentiles."""
    found = {}
    for v in srmi.variables:
        value = getattr(v, "no_value", None)
        if v.impute_var not in found and (v.parent is not None or v.sample.Where is not None):
            found[v.impute_var] = 0 if value is None else value
    return found


def _related(srmi: SRMI, kinds: dict[str, str]) -> tuple[list[str], dict[str, list[str]], list[list[str]]]:
    """What each variable's compared with: other predictors, its groups, and the other members' answers."""
    from ..srmi import _model_predictors

    made = {f for name, g in srmi.groups.items() for v in g.sources for f in g.feature_names(name, v)}
    schema = srmi.df.schema
    predictors = dict.fromkeys(p for v in srmi.variables for p in _model_predictors(v)[0])
    predictors = [
        p
        for p in predictors
        if p in schema and p not in kinds and p not in made and not p.startswith("___")
        and (schema[p].is_numeric() or schema[p] == pl.Boolean)
        and srmi.categories.get(p, []) is not None
        and p != srmi.defaults.weight
    ]  # fmt: skip
    by = {}
    for v in srmi.variables:
        #   The largest group of each kind
        for levels in group_sets((v.parameters or {}).get("group_levels")):
            if v.impute_var in kinds and levels[0] not in by.setdefault(v.impute_var, []):
                by[v.impute_var].append(levels[0])
        #   ... and an imputed group's larger ones
        for larger in getattr(v, "group_lookup", None) or {}:
            by.setdefault("", []).append(f"{larger}|{v.impute_var}")
    #   Every member's own answers (not the household's), whether or not the models use the others': a
    #       model that should and doesn't is what this is for. The others' are added up, so not for categories
    household = {v.impute_var for v in srmi.variables if v.unit is not None}
    others = [
        [name, v]
        for name, g in srmi.groups.items()
        for v in kinds
        if v in g.sources or (kinds[v] in ("yes/no", "number") and v not in household)
    ]
    return predictors, by, others


# ---------------------------------------------------------------------------
#   Results
# ---------------------------------------------------------------------------
class Validation(Serializable):
    """
    What SRMI.validate() found: estimates and individual answers, imputed
    against reported, for the people whose answers were hidden.

    Attributes
    ----------
    summary : pl.DataFrame
        One row for each variable: how many reported answers were hidden, the
        share of "yes" or the mean from the reported and the imputed answers,
        bias (imputed - reported), and over all of the variable's estimates,
        mean_error (the average of |bias| / se) and coverage. same is how often
        a person's own answer was imputed (by_chance: how often it would be if
        the same answers were shuffled), and rank_correlation is for numbers.
    estimates : pl.DataFrame
        Every estimate, as compare() returns them: shares, means, percentiles,
        by group (for a variable with group_levels=) and correlations with
        the other variables and the predictors, and between household members'
        (or partners') answers to the same question, even if the models don't
        use them.
    issues : pl.DataFrame
        The estimates that are clearly off, worst first: more than 3 standard
        errors from the reported one, or more than 2 and outside of its 95%
        interval. Printing the validation shows the first of them.
    srmi : SRMI
        The run with the hidden answers, for plot_convergence(), warnings() and
        df_implicates.

    Examples
    --------
    >>> check = srmi.validate(hide_share=0.2)
    >>> print(check)
    >>> check.issues.filter(pl.col("variable") == "earnings")

    A statistic of your own:

    >>> check.compare(lambda df: StatCalculator(df, statistics=stats, by={"state": ["state"]}))

    Later:

    >>> check = Validation.load("output/income.validation.srmi")
    """

    _save_suffix = "srmi_validation"
    _save_exclude_items = ["_srmi"]

    def __init__(self, path_model: str = ""):
        self.path_model = path_model
        self._srmi = None
        self.kinds, self.skips, self.weight = {}, {}, ""
        self.predictors, self.by, self.others = [], {}, []
        self.df_known = self.df_reported = None
        self.summary = self.estimates = None

    @property
    def srmi(self) -> SRMI:
        from ..srmi import SRMI

        if self._srmi is None:
            self._srmi = SRMI.load(self.path_model)
        return self._srmi

    @property
    def issues(self) -> pl.DataFrame:
        error = pl.col("error").abs()
        missed = ~pl.col("covered") & (error > _LARGE_MISS).fill_null(True)
        found = self.estimates.filter((error > _LARGE_BIAS).fill_null(False) | missed.fill_null(False))
        return found.sort(error, descending=True, nulls_last=True, maintain_order=True)

    def save(self, path: str = "") -> None:
        """Save it in the run's folder, or another. validate() already does the first."""
        super().save(path or f"{self.path_model}/validation")

    @classmethod
    def load(cls, path: str, **df_kwargs) -> Validation:
        """
        Load a saved validation.

        Parameters
        ----------
        path : str
            The folder of the validation's run: path_model= in validate(), or
            the SRMI's with .validation at the end.
        """
        for folder in (path, f"{path}.srmi", f"{path}.validation.srmi"):
            if os.path.isdir(f"{folder}/validation.{cls._save_suffix}"):
                path = f"{folder}/validation"
                break
        found = super().load(path, **df_kwargs)
        for name in ("df_known", "df_reported", "summary", "estimates"):
            setattr(found, name, nw.from_native(getattr(found, name)).lazy().collect().to_native())
        return found

    def __repr__(self) -> str:
        with pl.Config(
            tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3, tbl_hide_dataframe_shape=True,
            tbl_hide_column_data_types=True, thousands_separator=",", tbl_cell_numeric_alignment="RIGHT",
        ):  # fmt: skip
            return f"{self._headline()}\n\n{self._issues_text()}\n\nEach variable\n{self.summary}"

    def _issues_text(self) -> str:
        issues, n = self.issues, self.estimates.height
        if issues.is_empty():
            return "POTENTIAL ISSUES: none of the estimates are clearly off"
        text = (
            f"POTENTIAL ISSUES: {issues.height:,} of the {n:,} estimates are clearly off, where up to about "
            f"{max(1, round(0.05 * n)):,} would be by chance"
        )
        if issues.height > _ISSUES_SHOWN:
            text += f". The {_ISSUES_SHOWN} worst (.issues has them all):"
        #   ("correlation" with what, and "mean" in which group)
        shown = issues.head(_ISSUES_SHOWN).select(
            "variable",
            pl.when(pl.col("by") == "").then("statistic")
            .when(pl.col("statistic") == "correlation").then(pl.format("correlation with {}", "by"))
            .otherwise(pl.format("{}, {}", "statistic", "by")).alias("statistic"),
            "n", "reported", "imputed", "bias", pl.col("error").alias("bias / se"), "low", "high",
        )  # fmt: skip
        return f"{text}\n{shown}"

    # -----------------------------------------------------------------------
    def compare(self, function: Callable) -> pl.DataFrame:
        """
        Any estimates of yours, from the reported and the imputed answers of
        the same people: the ones that were hidden.

        Parameters
        ----------
        function : Callable
            Takes a dataframe and returns a StatCalculator, or another object
            with to_long(). It gets every column, for the hidden rows. An
            answer that wasn't reported is missing in both.

        Returns
        -------
        pl.DataFrame
            One row for each estimate, with:

            - reported, imputed : the estimates. imputed is the average over
              the completed files
            - bias : imputed - reported
            - se : the standard error of the reported one, if there is one
            - error : bias / se
            - low, high : where the reported one should be 95% of the time,
              from how much the completed files differ
            - covered : whether it is
        """

        values = ("estimate", "se", "df", "fmi")

        def long(df: pl.DataFrame) -> pl.DataFrame:
            table = function(self._as_given(df)).to_long()
            #   (with several by=, those with a missing group can't be told apart)
            return table.filter(~pl.struct(c for c in table.columns if c not in values).is_duplicated())

        reported = long(self._reported())
        keys = [c for c in reported.columns if c not in values]
        files = [long(df).select(*keys, pl.col("estimate").alias(f"___{i}")) for i, df in enumerate(self._completed())]
        table = reported.select(*keys, "estimate", "se")
        for df in files:
            table = table.join(df, on=keys, how="left", nulls_equal=True, maintain_order="left")
        imputed = table.select(f"___{i}" for i in range(len(files))).to_numpy()
        return _with_results(table.select(keys), table["estimate"].to_numpy(), table["se"].to_numpy(), imputed)

    # -----------------------------------------------------------------------
    def differences(
        self,
        df=None,
        columns: list[str] | None = None,
        variables: list[str] | None = None,
        whose: list[str] | None = None,
        categorical: list[str] | None = None,
    ) -> pl.DataFrame:
        """
        Where the reported and the imputed answers differ, by any column: a way
        to look for what a model is missing, including columns it was never given.

        Each variable is compared with every column for the person, for their
        partner and for the others in their household (each of the SRMI's
        groups), and with everyone's other imputed answers. For each of a
        column's values (or fifths, for a number), it compares the average of the
        reported answers with the average of the imputed ones.

        With many columns and variables, this can take a while. Pass columns=,
        variables= or whose= to do less.

        It's a list of what differs, not of what's wrong. Some reasons:

        - The model needs that column, or the partner's.
        - It's a total that includes the answer. It has to be calculated again
          from the imputed answers.
        - It wasn't known for the hidden people either, such as another question
          they didn't answer. Then no model could use it.
        - Chance, for the smaller ones.

        Parameters
        ----------
        df : DataFrame, optional
            More columns to look at, such as the original file. It's matched to
            the data by the SRMI's index=. By default, the SRMI's own data.
        columns : list[str], optional
            Only these columns. By default, all of them.
        variables : list[str], optional
            Only these imputed variables. By default, all of them.
        whose : list[str], optional
            Only the columns of the person ("") or of these groups, such as
            ["", "couple"]. By default, the person's and every group's.
        categorical : list[str], optional
            Numbers that are codes, such as occupations. Each of the most common
            is compared, instead of fifths. (Not needed with 25 values or fewer, or
            for the SRMI's own categories.)

        Returns
        -------
        pl.DataFrame
            One row for each variable and column that differ, largest first:

            - variable, by : the imputed variable, and the column
            - whose : "" for the person's own, or the group it's from ("couple", "hh")
            - group : the value where they differ the most, and n, how many people
            - reported, imputed : the averages there. A share for a yes/no, and for
              a number, the average percentile among people who have some
            - error : how much further apart they are than for everyone, in
              standard errors. At least 3
            - explains : how much of the variation in the reported answers is
              between the column's groups. Near 1, it nearly is the answer
            - in_model : whether the variable's model has it, by this name

        Examples
        --------
        >>> check = srmi.validate()
        >>> check.differences()
        >>> check.differences(original).filter(pl.col("variable") == "medicaid")
        """
        from .differences import find

        rows = self._reported()
        index = [c for c in self.srmi.index if not c.startswith("___")]
        given = _collected(self.srmi.df if df is None else df)
        if missing := [c for c in [*index, *(columns or [])] if c not in given.columns]:
            _fail_differences(f"{missing} not in the data")
        for name, asked, known in [("variables", variables, [*self.kinds]), ("whose", whose, ["", *self.srmi.groups])]:
            if unknown := [v for v in asked or [] if v not in known]:
                _fail_differences(f"{name}= has {unknown}, and it can have {known}")
        variables = [*self.kinds] if variables is None else variables
        whose = ["", *self.srmi.groups] if whose is None else whose
        if columns is None:
            columns = [c for c in given.columns if not c.startswith("___") and c not in (*index, self.weight)]
        columns = [c for c in columns if c not in self.kinds]
        given = given.select(*(c for c in index if c not in columns), *columns).cast({c: rows.schema[c] for c in index})
        if given.select(index).is_duplicated().any():
            _fail_differences(f"more than one row for some of {index}")
        given = rows.select(index).join(given, on=index, how="left", maintain_order="left")
        codes = [*(categorical or []), *self.srmi.categories]
        found = find(self, given, columns, codes, variables, whose)
        logger.info(f"differences(): {found.height:,} found, in {len(columns):,} columns and {len(variables):,} variables")
        return found

    # -----------------------------------------------------------------------
    #   The hidden rows of a file. An answer that wasn't hidden, or wasn't reported, is missing
    def by_columns(self) -> list[str]:
        return list(dict.fromkeys(c.split("|")[0] for columns in self.by.values() for c in columns))

    def _as_given(self, df: pl.DataFrame):
        return self.srmi._to_original_type(df.drop(_ROW, _CLUSTER, _WEIGHT))

    def _masked(self, df: pl.DataFrame) -> pl.DataFrame:
        known = self.df_known
        df = df.sort(_ROW)
        df = df.with_columns(pl.when(known[name]).then(pl.col(name)).otherwise(None).alias(name) for name in self.kinds)
        #   A larger group is known if the group in it is
        larger = [c.split("|") for c in self.by.get("", [])]
        df = df.with_columns(pl.when(known[small]).then(pl.col(big)).otherwise(None).alias(big) for big, small in larger)
        weight = pl.col(self.weight).cast(pl.Float64).fill_null(0) if self.weight else pl.lit(1.0)
        return df.with_columns(weight.alias(_WEIGHT), known[_CLUSTER])

    def _reported(self) -> pl.DataFrame:
        answers = self.df_reported
        fixed = _collected(self.srmi.df).filter(pl.col(_ROW).is_in(answers[_ROW].implode()))
        fixed = fixed.drop([c for c in answers.columns if c != _ROW], strict=False)
        fixed = fixed.select(c for c in fixed.columns if not c.startswith("___") or c == _ROW)
        return self._masked(fixed.join(answers, on=_ROW, how="left"))

    def _completed(self):
        columns = None
        types = {**_collected(self.srmi.df).schema, **self.df_reported.schema}
        for implicate in self.srmi.implicates:
            hidden = pl.col(_ROW).is_in(self.df_known[_ROW].implode())
            df = _collected(nw.from_native(implicate.df_full(drop_flags=True)).lazy().to_native().filter(hidden))
            columns = columns or [c for c in df.columns if not c.startswith("___") or c == _ROW]
            #   (the imputed ones can be stored as a smaller type, and 1.0 and 1 are different groups in a table)
            yield self._masked(df.select(columns).cast({name: types[name] for name in columns if name in types}))

    # -----------------------------------------------------------------------
    def _score(self) -> None:
        reported = self._reported()
        plan = self._plan(reported)
        value, se, n = self._estimate(reported, plan, with_se=True)
        imputed, people = [], []
        for df in self._completed():
            imputed.append(self._estimate(df, plan)[0])
            people.append(self._individuals(reported, df))
        keys = pl.DataFrame(
            [p["key"] for p in plan] + self._pairs(reported)[1],
            schema={"variable": pl.String, "statistic": pl.String, "by": pl.String},
            orient="row",
        ).with_columns(pl.Series("n", n, dtype=pl.Int64))
        table = _with_results(keys, value, se, np.array(imputed).T)
        self.estimates = table.filter((pl.col("n") >= MIN_PEOPLE) & pl.col("reported").is_not_null())
        self._summarize(pl.concat(people))
        logger.info(self._headline())

    def _plan(self, reported: pl.DataFrame) -> list[dict]:
        """What to estimate: its name, the values, and who it's for."""
        plan = []

        def add(variable, statistic, value, where=None, q=None, by=""):
            where = pl.lit(True) if where is None else where
            plan.append(dict(key=(variable, statistic, by), value=value, where=where, q=q))

        def most_common(column):
            counts = reported.filter(pl.col(column).is_not_null()).group_by(column).len().filter(pl.col("len") >= MIN_PEOPLE)
            return sorted(counts.sort("len", column, descending=[True, False])[column].head(_MOST_CATEGORIES).to_list())

        larger = [c.split("|") for c in self.by.get("", [])]
        for name, kind in self.kinds.items():
            x, some = pl.col(name), None
            if kind == "yes/no":
                add(name, "share", x)
            elif kind != "number":
                for column in [name, *dict.fromkeys(big for big, small in larger if small == name)]:
                    for category in most_common(column):
                        statistic = f"share {category}" if column == name else f"share {column}={category}"
                        add(name, statistic, pl.col(column) == category)
            else:
                some = x != self.skips[name] if name in self.skips else None
                add(name, "mean", x, some)
                for q in _PERCENTILES:
                    add(name, f"p{100 * q:.0f}", x, some, q)
            if kind in ("category",):
                continue
            #   (large amounts would hide everything else)
            positive = kind == "number" and (reported.filter(some if some is not None else True)[name].drop_nulls() > 0).all()
            y, statistic = (x.cast(pl.Float64).log(), "mean log") if positive else (x, "share" if kind == "yes/no" else "mean")
            for column in self.by.get(name, []):
                for value in most_common(column) if column in reported.columns else []:
                    here = pl.col(column) == value
                    add(name, statistic, y, here if some is None else here & some, by=f"{column}={value}")
        return plan

    def _estimate(self, df: pl.DataFrame, plan: list[dict], with_se: bool = False):
        values, ses, ns = [], [], []
        for p in plan:
            d = df.lazy().filter(p["where"]).select(p["value"].cast(pl.Float64).alias("x"), _WEIGHT, _CLUSTER).drop_nulls().collect()
            x, w, unit = (d[c].to_numpy() for c in ("x", _WEIGHT, _CLUSTER))
            if not w.sum() > 0:
                x = np.array([])
            value = _mean(x, w) if p["q"] is None else _quantile(x, w, p["q"])
            values.append(value)
            ns.append(len(x))
            if with_se:
                ses.append(_mean_se(x, w, unit) if p["q"] is None else _quantile_se(x, w, unit, p["q"]))
        r, n, se = self._correlations(df, with_se)
        ses.extend(se)
        return np.concatenate([values, r]), np.array(ses), [*ns, *n.astype(int).tolist()]

    # -----------------------------------------------------------------------
    def _pairs(self, df: pl.DataFrame) -> tuple[list[tuple[int, int]], list[tuple]]:
        """Which columns of _ranks() to correlate, and their names."""
        names = self._rank_names(df)
        n = sum(kind != "category" for kind in self.kinds.values())
        pairs = [(i, j) for i in range(n) for j in range(i + 1, len(names)) if j >= n or i < j]
        #   (another member's answer: only with the same one of one's own)
        pairs = [(i, j) for i, j in pairs if not isinstance(names[j], tuple) or names[j][1] == names[i]]
        label = [n if isinstance(n, str) else f"{n[1]} ({n[0]})" for n in names]
        return pairs, [(label[i], "correlation", label[j]) for i, j in pairs]

    def _rank_names(self, df: pl.DataFrame) -> list:
        mine = [name for name, kind in self.kinds.items() if kind != "category"]
        others = [(g, v) for g, v in self.others if v in mine]
        return [*mine, *(p for p in self.predictors if p in df.columns), *others]

    def _correlations(self, df: pl.DataFrame, with_se: bool):
        """
        Rank correlations (an amount's is among people who have one), how many
        people each is from, and their standard errors. For a y/n, how many is
        the smaller of the yeses and the noes: with a few, one person decides it.
        """
        names = self._rank_names(df)
        srmi_groups = self.srmi.groups
        df = _with_index(df, srmi_groups)
        columns = []
        for name in names:
            if isinstance(name, tuple):
                x = _others_answer(srmi_groups[name[0]], *name)
                skip = self.skips.get(name[1])
            else:
                x, skip = pl.col(name), self.skips.get(name)
            x = x.cast(self._order(name)) if self._order(name) is not None else x
            if skip is not None and self.kinds.get(name if isinstance(name, str) else name[1]) == "number":
                x = pl.when(x != skip).then(x)
            columns.append(x.rank().cast(pl.Float64))
        every = max(1, -(-df.height // _MOST_ROWS))
        ranks = [df.select(x.alias("x") / df.height - 0.5)["x"].gather_every(every) for x in columns]
        pairs, _ = self._pairs(df)
        df = df.gather_every(every)
        w = df[_WEIGHT].to_numpy()
        two_values = np.array([x.drop_nulls().n_unique() <= 2 for x in ranks])
        X = np.zeros((df.height, len(names)), dtype=np.float32)
        K = np.zeros_like(X)
        for j, x in enumerate(ranks):
            here = x.is_not_null().to_numpy()
            if here.any():
                K[:, j] = here
                X[:, j] = x.fill_null(0).to_numpy()
        p = len(names)
        S = {k: np.zeros((p, p)) for k in ("w", "ww", "n", "high", "x", "xx", "xy")}
        middle = np.array([(x.min() + x.max()) / 2 if x.null_count() < len(x) else 0 for x in ranks], dtype=np.float32)
        for start in range(0, df.height, 20_000):
            x, k, v = X[start : start + 20_000], K[start : start + 20_000], w[start : start + 20_000, None]
            S["n"] += k.T @ k
            S["w"] += (k * v).T @ k
            S["ww"] += (k * v**2).T @ k
            S["high"] += (k * (x > middle)).T @ k
            S["x"] += (x * v).T @ k
            S["xx"] += (x**2 * v).T @ k
            S["xy"] += (x * v).T @ x
        i, j = np.array(pairs, dtype=int).reshape(-1, 2).T
        with np.errstate(invalid="ignore", divide="ignore"):
            total = S["w"][i, j]
            a, b = S["x"][i, j] / total, S["x"][j, i] / total
            va, vb = S["xx"][i, j] / total - a**2, S["xx"][j, i] / total - b**2
            r = (S["xy"][i, j] / total - a * b) / np.sqrt(va * vb)
            #   (nothing if one of them's the same for everyone, apart from rounding)
            r = np.where((va > 1e-6) & (vb > 1e-6), r, np.nan)
        n = S["n"][i, j]
        for a_, b_ in ((i, j), (j, i)):
            high = S["high"][a_, b_]
            n = np.where(two_values[a_], np.minimum(n, np.minimum(high, S["n"][a_, b_] - high)), n)
        if not with_se:
            return r, n, []

        #   From how much the units (households) differ, as for a mean
        order = np.argsort(df[_CLUSTER].to_numpy(), kind="stable")
        starts = np.flatnonzero(np.diff(df[_CLUSTER].to_numpy()[order], prepend=-1))
        X, K, w = X[order], K[order], w[order, None]
        se = np.full(len(r), np.nan)
        for start in range(0, len(r), 50):
            these = slice(start, start + 50)
            ii, jj = i[these], j[these]
            with np.errstate(invalid="ignore", divide="ignore"):
                x = (X[:, ii] - a[these]) / np.sqrt(va[these])
                y = (X[:, jj] - b[these]) / np.sqrt(vb[these])
                u = K[:, ii] * K[:, jj] * w * (x * y - r[these] * (x**2 + y**2) / 2) / total[these]
            se[these] = np.sqrt((np.add.reduceat(u, starts, axis=0) ** 2).sum(axis=0))
        #   With two rare answers that nobody gave both of, that's almost 0, as if a different sample
        #       couldn't have had any either. So at least what it is for as many people, one by one
        with np.errstate(invalid="ignore", divide="ignore"):
            least = (1 - r**2) * np.sqrt(S["ww"][i, j]) / total
        return r, n, np.fmax(se, least)

    def _order(self, name) -> pl.Enum | None:
        """For text categories with an order."""
        name = name if isinstance(name, str) else name[1]
        order = self.srmi.categories.get(name)
        return pl.Enum(order) if order and isinstance(order[0], str) else None

    # -----------------------------------------------------------------------
    def _individuals(self, reported: pl.DataFrame, imputed: pl.DataFrame) -> pl.DataFrame:
        rows = []
        for name, kind in self.kinds.items():
            d = pl.DataFrame({"t": reported[name], "i": imputed[name], "w": reported[_WEIGHT]}).drop_nulls()
            row = dict(variable=name, same=None, by_chance=None, rank_correlation=None)
            if d.height and kind != "number":
                row["same"] = _mean((d["t"] == d["i"]).cast(pl.Float64).to_numpy(), d["w"].to_numpy())
                shares = [d.group_by(pl.col(c).alias("k")).agg((pl.col("w").sum() / d["w"].sum()).alias(c)) for c in "ti"]
                both = shares[0].join(shares[1], on="k")
                row["by_chance"] = float((both["t"] * both["i"]).sum())
            if d.height > 2 and kind in ("number", "ordered"):
                order = self._order(name)
                d = d.with_columns(pl.col("t", "i").cast(order)) if order is not None else d
                if kind == "number" and name in self.skips:
                    d = d.filter((pl.col("t") != self.skips[name]) & (pl.col("i") != self.skips[name]))
                r = d.select(pl.corr(pl.col("t").rank(), pl.col("i").rank())).item() if d.height > 2 else None
                row["rank_correlation"] = r
            rows.append(row)
        schema = {"variable": pl.String, "same": pl.Float64, "by_chance": pl.Float64, "rank_correlation": pl.Float64}
        return pl.DataFrame(rows, schema=schema)

    def _summarize(self, people: pl.DataFrame) -> None:
        #   (a correlation is about both of its variables)
        e = self.estimates
        both = pl.concat([e, e.filter(pl.col("statistic") == "correlation").with_columns(pl.col("by").alias("variable"))])
        scores = both.group_by("variable").agg(
            pl.len().alias("n_estimates"),
            pl.col("error").abs().mean().alias("mean_error"),
            pl.col("covered").mean().alias("coverage"),
        )
        #   The variable's own share or mean, among everyone it's for
        overall = e.filter((pl.col("by") == "") & pl.col("statistic").is_in(["share", "mean"]))
        overall = overall.select("variable", "reported", "imputed", "bias", "se")
        n = pl.DataFrame({"variable": list(self.kinds), "n": [int(self.df_known[v].sum()) for v in self.kinds]})
        people = people.with_columns(pl.selectors.float().fill_nan(None)).group_by("variable").mean()
        self.summary = n
        for table in (overall, scores, people):
            self.summary = self.summary.join(table, on="variable", how="left", maintain_order="left")

    def _headline(self) -> str:
        covered, error = self.estimates["covered"].mean(), self.estimates["error"].abs().mean()
        text = f"{self.estimates.height:,} estimates for the {self.df_known.height:,} people whose answers were hidden"
        if error is not None:
            text += f". On average, the imputed ones are {error:.2f} standard errors from the reported ones"
        if covered is not None:
            text += f", and the 95% intervals cover {covered:.0%} of them"
        if not self.issues.is_empty():
            text += f". {self.issues.height:,} are clearly off"
        return text


# ---------------------------------------------------------------------------
#   Statistics
# ---------------------------------------------------------------------------
def _collected(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def _others_answer(group, name: str, variable: str) -> pl.Expr:
    """The sum of the other members' answers, if every one of them was hidden and had been reported."""
    index = [c for c in group.index_columns(name)]
    x = pl.col(variable)
    n_others = pl.col(group.n_name(name))
    n = x.is_not_null().sum().over(index).cast(pl.Int64) - x.is_not_null().cast(pl.Int64)
    total = x.cast(pl.Float64).fill_null(0)
    return pl.when((n_others > 0) & (n == n_others)).then(total.sum().over(index) - total)


def _mean(x, w) -> float:
    return float(x @ w / w.sum()) if len(x) else np.nan


def _mean_se(x, w, unit) -> float:
    """From how much the units (households) differ."""
    if len(x) < 2:
        return np.nan
    by_unit = np.bincount(np.unique(unit, return_inverse=True)[1], weights=w * (x - _mean(x, w))) / w.sum()
    g = len(by_unit)
    return float(np.sqrt(g / (g - 1) * (by_unit**2).sum())) if g > 1 else np.nan


def _quantile(x, w, q) -> float:
    if not len(x):
        return np.nan
    order = np.argsort(x, kind="stable")
    total = np.cumsum(w[order])
    return float(x[order][min(np.searchsorted(total, np.clip(q, 0, 1) * total[-1]), len(x) - 1)])


def _quantile_se(x, w, unit, q) -> float:
    """Woodruff: the interval for the share below it, as an interval for the percentile."""
    if len(x) < 2:
        return np.nan
    se = _mean_se((x <= _quantile(x, w, q)).astype(float), w, unit)
    z = 1.96
    return (_quantile(x, w, q + z * se) - _quantile(x, w, q - z * se)) / (2 * z) if se > 0 else np.nan


def _with_results(keys: pl.DataFrame, reported, se, imputed) -> pl.DataFrame:
    """The columns compare() describes. imputed: a column for each completed file."""
    reported, se = np.asarray(reported, dtype=float), np.asarray(se, dtype=float)
    m = imputed.shape[1]
    mean = imputed.mean(axis=1)
    bias = mean - reported
    with np.errstate(invalid="ignore", divide="ignore"):
        error = np.where(se > 1e-12, bias / se, np.nan)
    table = keys.with_columns(reported=reported, imputed=mean, bias=bias, se=se, error=error)
    if m > 1:
        half = t_dist.ppf(0.975, m - 1) * np.sqrt((1 + 1 / m) * imputed.var(axis=1, ddof=1))
        table = table.with_columns(low=mean - half, high=mean + half)
        #   (rounding, if every file has the same estimate)
        near = 1e-9 * (1 + np.abs(reported))
        inside = pl.Series((np.abs(bias) <= half + near))
        known = pl.Series(np.isfinite(half) & np.isfinite(bias))
        table = table.with_columns(pl.when(known).then(inside).otherwise(None).alias("covered"))
    else:
        nothing = pl.lit(None, dtype=pl.Float64)
        table = table.with_columns(low=nothing, high=nothing, covered=pl.lit(None, dtype=pl.Boolean))
    return table.with_columns(pl.selectors.float().fill_nan(None))
