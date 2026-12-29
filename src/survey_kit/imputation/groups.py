"""
Groups of rows that belong together - households, families, couples - for
SRMI(groups={name: Group(...)}).

A group gives every row features built from the OTHER members' values,
"me vs. the rest of my group":
    {name}_oth_{v}   sum of v over the other members (a count for a
                     True/False v)
    {name}_tot_{v}   sum over all members (only with total=True)
    {name}_n_oth     how many other members there are
for each source variable v. Their number doesn't depend on group size. SRMI
builds them, refreshes v's after each imputation of v, and leaves out of
the first iteration those whose v hasn't been imputed yet.

A group with a representative (e.g. the householder) also holds unit-level
variables - Variable(unit=name): imputed on the representative's row only
and copied to every member.

Within-unit draws: a variable whose own features are in its model (e.g.
couple_oth_div in the model for div) is drawn member by member, in row
order, its features refreshed between rounds - see Impute._draw_rounds.

Values pair members often share (joint accounts): detect_shared_values
finds them, shared_value (Variable.shared_value) splits a Variable into a
draw for one member, whether the other's is the same, and the other's when
it isn't.
"""

from __future__ import annotations

import narwhals as nw
import polars as pl

from .. import logger
from ..serializable import Serializable


class Group(Serializable):
    """
    Rows that belong together, and the source variables to summarize over
    them.

    Parameters
    ----------
    index : str | nw.Expr | list[str | nw.Expr]
        What identifies a group - column names and/or expressions (an
        expression is stored as a column named ___group_{name}_{i}___).
    sources : list[str], optional
        Variables to build {name}_oth_{v} (and {name}_tot_{v}) for.
    members : nw.Expr, optional
        Which rows count as members to sum over, e.g. the parents in a
        family. Every row gets the features; a row that isn't a member sees
        all of the members. By default, every row.
    representative : nw.Expr, optional
        The one row per group that holds its unit-level variables (e.g. the
        householder). Needed for Variable(unit=name).
    total : bool, optional
        Also build {name}_tot_{v}, the sum over every member. By default
        False (it's own value + {name}_oth_{v}).
    count_missing : bool, optional
        Also build {name}_miss_{v}, how many of the other members' values
        are missing: {name}_oth_{v} counts them as 0, so without it a
        partner whose amount isn't known looks like one with none. For
        sources that stay missing because they aren't imputed, or variables
        you impute in several steps. (Otherwise it's always 0: SRMI leaves a
        source's columns out of the models until it's been imputed.) By
        default False.
    prefix : str, optional
        Start the names with this instead: {prefix}{v} for {name}_oth_{v},
        and {prefix}tot_{v}, {prefix}miss_{v} and {prefix}n_oth. E.g. "sp_"
        for spouses makes sp_earnings.
    alone_value : float, optional
        The sum over the other members for a row without any. By default 0;
        None makes it missing.
    in_every_model : bool, optional
        Add its columns to the models that add() makes. By default True. If
        False, they're only in the models you put them in.
    """

    _save_suffix = "srmi.group"

    def __init__(
        self,
        index: str | nw.Expr | list[str | nw.Expr],
        sources: list[str] | None = None,
        members: nw.Expr | None = None,
        representative: nw.Expr | None = None,
        total: bool = False,
        count_missing: bool = False,
        prefix: str | None = None,
        alone_value: float | None = 0,
        in_every_model: bool = True,
    ):
        self.index = index if isinstance(index, list) else [index]
        self.sources = list(sources) if sources is not None else []
        self.members = members
        self.representative = representative
        self.total = total
        self.count_missing = count_missing
        self.prefix = prefix
        self.alone_value = alone_value
        self.in_every_model = in_every_model
        #   SRMI.Household: the sources are all of the answers that add() imputes, and their
        #       columns are only in the data while a model uses them (see with_others()). They're in
        #       the same question's model (if same_question), and the ones listed in every_model are in
        #       all of them
        self.automatic = False
        self.same_question = True
        self.every_model = []
        #   ... and its summaries of the household, {column: Household.Summary}: always in the data,
        #       and kept up to date (see with_summaries()). summary_alone: where there's nobody to have one
        self.summaries = {}
        self.summary_alone = None

    @classmethod
    def pairs(
        cls, unit: str | list[str], line: str, pointer: str, **kwargs
    ) -> Group:
        """
        Pairs from a symmetric pointer within a unit, e.g. spouses: rows
        whose pointer names each other's line number. A row whose pointer
        is missing or not positive is a group of one.

        Parameters
        ----------
        unit : str | list[str]
            The unit both are in (e.g. the household id).
        line : str
            The row's line number within the unit.
        pointer : str
            The line number of its pair (e.g. the spouse's line).
        **kwargs
            Passed to Group (sources, members, ...).

        Examples
        --------
        >>> SRMI.Group.pairs(unit="h_seq", line="a_lineno", pointer="a_spouse",
        ...                  sources=["ern_val"])
        """
        unit = unit if isinstance(unit, list) else [unit]
        paired = nw.col(pointer).fill_null(0) > 0
        key = (
            nw.when(paired)
            .then(nw.min_horizontal(nw.col(line), nw.col(pointer)))
            .otherwise(-1 - nw.col(line))
        )
        return cls(index=unit + [key], **kwargs)

    def index_columns(self, name: str) -> list[str]:
        return [
            ci if isinstance(ci, str) else f"___group_{name}_{i}___"
            for i, ci in enumerate(self.index)
        ]

    #   (groups saved before count_missing and prefix existed load without them)
    def _start(self, name: str) -> str:
        return getattr(self, "prefix", None) or f"{name}_"

    def others_name(self, name: str, var: str) -> str:
        """The sum over the other members."""
        prefix = getattr(self, "prefix", None)
        return f"{prefix}{var}" if prefix else f"{name}_oth_{var}"

    def total_name(self, name: str, var: str) -> str:
        return f"{self._start(name)}tot_{var}"

    def missing_name(self, name: str, var: str) -> str:
        return f"{self._start(name)}miss_{var}"

    def n_name(self, name: str) -> str:
        return f"{self._start(name)}n_oth"

    def feature_names(self, name: str, var: str) -> list[str]:
        return (
            [self.others_name(name, var)]
            + ([self.total_name(name, var)] if self.total else [])
            + ([self.missing_name(name, var)] if getattr(self, "count_missing", False) else [])
        )

    def summaries_of(self, var: str) -> list[str]:
        """The summaries' columns that use var."""
        return [column for column, summary in self.summaries.items() if var in summary.uses]

    def _member(self, name: str) -> nw.Expr:
        if self.members is not None:
            return self.members.fill_null(False)
        #   Every row (from a column: a literal can't be summed over a window)
        first = nw.col(self.index_columns(name)[0])
        return first.is_null() | ~first.is_null()

    def index_exprs(self, name: str) -> list[nw.Expr]:
        return [
            ci.alias(coli)
            for ci, coli in zip(self.index, self.index_columns(name))
            if not isinstance(ci, str)
        ]

    def n_expr(self, name: str) -> nw.Expr:
        member = self._member(name).cast(nw.Int64)
        return (member.sum().over(*self.index_columns(name)) - member).alias(
            self.n_name(name)
        )

    def feature_exprs(self, name: str, var: str, dtype) -> list[nw.Expr]:
        boolean = dtype == nw.Boolean
        value = nw.col(var).cast(nw.Int64 if boolean else nw.Float64).fill_null(0)
        own = nw.when(self._member(name)).then(value).otherwise(0)
        total = own.sum().over(*self.index_columns(name))
        others = total - own
        alone_value = getattr(self, "alone_value", 0)
        if alone_value != 0:
            member = self._member(name).cast(nw.Int64)
            n_others = member.sum().over(*self.index_columns(name)) - member
            others = nw.when(n_others > 0).then(others).otherwise(nw.lit(alone_value))
        exprs = [others.alias(self.others_name(name, var))]
        if self.total:
            exprs.append(total.alias(self.total_name(name, var)))
        if getattr(self, "count_missing", False):
            missing = (self._member(name) & nw.col(var).is_null()).cast(nw.Int64)
            exprs.append(
                (missing.sum().over(*self.index_columns(name)) - missing).alias(self.missing_name(name, var))
            )
        return exprs

    def broadcast_expr(self, name: str, var: str, dtype) -> nw.Expr:
        """var on every row = the representative's value (unit-level variables)."""
        boolean = dtype == nw.Boolean
        value = nw.col(var).cast(nw.Int8) if boolean else nw.col(var)
        shared = (
            nw.when(self.representative.fill_null(False))
            .then(value)
            .max()
            .over(*self.index_columns(name))
        )
        return (shared == 1 if boolean else shared.cast(dtype)).alias(var)


def changed_by(variable) -> list[str]:
    """
    The variables that change when this one is imputed: itself, what comes with it
    from its donor, and the ones that follow from it (such as an amount from its y/n).
    """
    names = [
        variable.impute_var,
        getattr(variable, "question", None),
        *((variable.parameters or {}).get("donate_list") or []),
        *getattr(variable, "group_refresh", []),
        *getattr(variable, "group_lookup", {}),
        *getattr(variable, "asked_after", []),
    ]
    return [name for name in dict.fromkeys(names) if name is not None]


def features_of(groups: dict[str, Group], var: str) -> list[str]:
    """Every feature column built from var."""
    return [
        f for name, g in groups.items()
        for f in [*(g.feature_names(name, var) if var in g.sources else []), *g.summaries_of(var)]
    ]  # fmt: skip


def own_features(groups: dict[str, Group], var: str, model_vars: list[str]) -> list[str]:
    """Groups whose features of var are in this model (var's own features)."""
    return [
        name
        for name, g in groups.items()
        if any(f in model_vars for f in features_of({name: g}, var))
    ]


def with_features(df, groups: dict[str, Group], variables: list[str] | None = None, without_me: bool = False):
    """
    Add (or refresh) the groups' index columns and features. variables:
    only those built from these variables (and no index/count columns), by
    default everything. An automatic group's are refreshed if they're there.
    """
    if not groups:
        return df
    df = nw.from_native(df)
    schema = df.collect_schema()
    exprs = []
    if variables is None:
        df = df.with_columns(
            [e for name, g in groups.items() for e in g.index_exprs(name)]
        )
        exprs.extend(g.n_expr(name) for name, g in groups.items())
    for name, g in groups.items():
        for var in g.sources:
            if g.automatic and g.others_name(name, var) not in schema:
                continue
            if variables is None or var in variables:
                exprs.extend(g.feature_exprs(name, var, schema[var]))
    if exprs:
        df = df.with_columns(exprs)
    df = df.to_native()
    for name, g in groups.items():
        changed = g.summaries if variables is None else {c for var in variables for c in g.summaries_of(var)}
        df = with_summaries(df, g, name, [column for column in g.summaries if column in changed], without_me)
    return df


def with_summaries(df, group: Group, name: str, columns: list[str], without_me: bool = False):
    """
    df with these of the group's summaries. (One that uses a variable that isn't in
    the data yet, as add() can make it, is left for later: see add_variables.finish().)

    without_me: everyone's is only about the others, for the model of a variable that
    they use, which can't have the person's own answer. After it's imputed, they're
    made as they were asked for.
    """
    df = nw.from_native(df).lazy().collect().to_native() if columns else df
    columns = [column for column in columns if set(group.summaries[column].uses) <= set(df.columns)]
    if not columns:
        return df
    index = group.index_columns(name)
    each = {column: group.summaries[column].each(df, column) for column in columns}
    values = df.select(index).with_columns(**each)
    return df.with_columns(
        values.select(group.summaries[column].over(column, index, group.summary_alone, without_me) for column in columns)
    )


def automatic_features(groups: dict[str, Group]) -> list[str]:
    automatic = {name: g for name, g in groups.items() if g.automatic}
    return [f for name, g in automatic.items() for var in g.sources for f in g.feature_names(name, var)]


def with_others(df, group: Group, name: str, variables: list[str]):
    """
    df with an automatic group's columns from these variables, as they are now.
    (With one other member they're that row's values. Finding it once is
    faster than a sum for each variable.)
    """
    df = nw.from_native(df).lazy().collect().to_native()
    n_others = pl.col(group.n_name(name))
    if (df[group.n_name(name)].max() or 0) > 1:
        schema = nw.from_native(df).schema
        exprs = [e for var in variables for e in group.feature_exprs(name, var, schema[var])]
        return nw.from_native(df).with_columns(exprs).to_native()
    other = df.with_row_index("___row___").select(pl.col("___row___").reverse().over(group.index_columns(name)))
    return df.with_columns(
        pl.when(n_others > 0)
        .then(pl.col(var).cast(pl.Float64).fill_null(0).gather(other.to_series()))
        .otherwise(group.alone_value)
        .alias(group.others_name(name, var))
        for var in variables
    )


def validate(df, groups: dict[str, Group]) -> None:
    """Sources exist, and each representative is at most one row per group."""
    columns = nw.from_native(df).collect_schema().names()
    for name, g in groups.items():
        missing = [v for v in g.sources if v not in columns]
        if missing:
            raise ValueError(f"Group {name!r}: sources not in the data: {missing}")
        schema = nw.from_native(df).collect_schema()
        if text := [v for v in g.sources if schema[v] in (nw.String, nw.Categorical, nw.Enum)]:
            raise ValueError(
                f"Group {name!r}: {text} in sources= is text, so the others' values can't be added up. Take it out, or "
                "use a True/False variable for the category that matters"
            )
        if g.representative is not None:
            n_rep = (
                nw.from_native(df)
                .with_columns(g.index_exprs(name))
                .group_by(g.index_columns(name))
                .agg(g.representative.fill_null(False).cast(nw.Int64).sum().alias("n"))
                .select(nw.col("n").max())
                .lazy()
                .collect()
                .item()
            )
            if n_rep > 1:
                raise ValueError(
                    f"Group {name!r}: more than one representative in a group ({n_rep})"
                )


def rounds_group(groups: dict[str, Group], df, names: list[str]) -> str:
    """
    Of the groups a variable's own features come from, the one to run its
    rounds over: the largest (fewest groups), which the others must nest in.
    """
    if len(names) == 1:
        return names[0]
    df = nw.from_native(df).lazy()
    sizes = {
        name: df.select(groups[name].index_columns(name)).unique().collect().shape[0]
        for name in names
    }
    largest = min(sizes, key=sizes.get)
    big = groups[largest].index_columns(largest)
    for name in names:
        if name == largest:
            continue
        small = groups[name].index_columns(name)
        #   Both can hold the unit id (couples within households)
        n_parent = df.select(list(dict.fromkeys(small + big))).unique().collect().shape[0]
        if n_parent != sizes[name]:
            raise ValueError(
                f"Within-unit rounds: group {name!r} doesn't nest in {largest!r} - "
                "a variable's own features must come from nested groups"
            )
    logger.info(f"     Within-unit rounds over group {largest!r}")
    return largest


def _pair_columns(group: str, v: str) -> list[str]:
    return [f"___{group}_{v}_{s}___" for s in ("role", "first", "pobs", "pbase", "same")]


def _partner_value(g: Group, group: str, v: str) -> nw.Expr:
    """The other row's exact value (sum - own isn't exact in floating point)."""
    is_first = nw.col(_pair_columns(group, v)[1])

    def value_if(cond):
        return nw.when(cond).then(nw.col(v)).max().over(*g.index_columns(group))

    return nw.when(is_first).then(value_if(~is_first)).otherwise(value_if(is_first))


def _partner_in_base(g: Group, group: str, v: str, base: nw.Expr | None, has_partner: nw.Expr) -> nw.Expr:
    pbase = _pair_columns(group, v)[3]
    if base is None:
        #   No Where: everyone is in it
        return has_partner.alias(pbase)
    b = base.fill_null(False).cast(nw.Int64)
    return (has_partner & ((b.sum().over(*g.index_columns(group)) - b) > 0)).alias(pbase)


def pair_roles(df, groups: dict[str, Group], group: str, v: str, base: nw.Expr | None):
    """shared_value()'s columns: who's first and second, from which values are missing in df."""
    g = groups[group]
    idx = g.index_columns(group)
    role, first, pobs, pbase, same = _pair_columns(group, v)
    df = nw.from_native(df).lazy().collect()
    df = df.drop([role, first, pobs, pbase, same], strict=False)
    df = df.with_columns(g.index_exprs(group)).with_row_index("___r___")
    size = nw.col("___r___").count().over(*idx)
    if df.select(size.max()).item() > 2:
        raise ValueError(f"shared_value: group {group!r} has more than 2 members")
    has_partner = size == 2
    miss = nw.col(v).is_null()
    m = miss.cast(nw.Int64)
    partner_miss = (m.sum().over(*idx) - m) > 0
    df = df.with_columns(
        (has_partner & (nw.col("___r___") == nw.col("___r___").min().over(*idx))).alias(first)
    )
    later = has_partner & ~nw.col(first)
    in_base = base.fill_null(False) if base is not None else has_partner
    df = (
        df.with_columns(
            nw.when(miss & has_partner & (~partner_miss | later))
            .then(2)
            .when(miss)
            .then(1)
            .otherwise(None)
            .cast(nw.Int8)
            .alias(role),
            (~miss & has_partner & ~partner_miss).alias(pobs),
            _partner_in_base(g, group, v, base, has_partner),
        )
        .with_columns(
            nw.when(nw.col(pobs) & in_base & nw.col(pbase))
            .then(nw.col(v) == _partner_value(g, group, v))
            .otherwise(None)
            .alias(same)
        )
        .drop(["___r___"] + [c for c in idx if c.startswith("___group_")])
    )
    return df.to_native()


def shared_value(
    df,
    variable,
    groups: dict[str, Group],
    group: str,
    eq_model: list[str] | str | None = None,
    eq_modeltype=None,
    eq_parameters: dict | None = None,
):
    """
    Split one Variable for a value pair members often share (joint
    interest, rent) into three draws per pair:
        A  the first member's value, not conditioning on the partner's (no
           group features of v at all)
        B  is the second member's value the same as the partner's? (a
           True/False variable, ___{group}_same_{v}___; True copies it)
        C  the second member's value when it isn't the same, given the
           partner's ({group}_oth_{v} added to the model)
    A member is "second" when its partner reported, or when both are
    missing and it comes later in row order. B is fit to pairs where both
    reported a value inside variable's Where (e.g. both had dividends), C
    to reporters whose reported partner's value differs (including a
    partner outside Where, e.g. no dividends).

    df : the data, for the pair roles (from v's original missingness)
    variable : the Variable to split (e.g. two_part's value variable); A
        and C keep its model, parameters, Where and transforms
    groups : the groups passed to SRMI
    group : the pair group (Group.pairs), with v in its sources
    eq_model, eq_modeltype, eq_parameters : B's model, by default variable's
        model with {group}_oth_{v}, and its modeltype as a binary model
        (Regression/pmm -> Logit, LightGBM -> binary objective)

    Returns (df, [A, B, C]) - df with the role columns added; use it to
    build SRMI.
    """
    from copy import deepcopy

    from .imputer import Imputer, draws
    from .parameters import Parameters
    from .variable import Variable, default_parameters

    g = groups[group]
    v = variable.impute_var
    oth = g.others_name(group, v)
    if v not in g.sources:
        raise ValueError(f"shared_value: {v!r} isn't a source of group {group!r}")
    if g.members is not None:
        raise ValueError("shared_value: needs a pair group without members=")
    if variable.modeltype is not None and not variable.parameters:
        variable = deepcopy(variable)
        variable.parameters = default_parameters(variable.modeltype, v)

    role, first, pobs, pbase, same = _pair_columns(group, v)
    base = variable.sample.Where
    df = pair_roles(df, groups, group, v, base)

    def _and(a, b):
        return b if a is None else a & b

    #   In the implicate: partner in Where, from the current values
    refresh_pbase = _partner_in_base(g, group, v, base, nw.col(g.n_name(group)) > 0)
    r = nw.col(role)
    eq = nw.col(same).fill_null(False)
    own_base = base.fill_null(False) if base is not None else nw.col(g.n_name(group)) > 0

    def with_feature(model):
        if isinstance(model, list):
            return model if oth in model else model + [oth]
        return model if oth in model else f"{model} + {oth}"

    #   A: the first member
    draw_first = deepcopy(variable)
    draw_first.within_unit = False
    draw_first.sample = draw_first.sample.with_Where_impute(
        _and(draw_first.sample.Where_impute_original, r == 1)
    )
    draw_first.predictors = draw_first.predictors.with_exclude(
        list(draw_first.predictors.exclude) + features_of(groups, v)
    )

    #   B: same as the partner?
    if eq_modeltype is None:
        eq_modeltype = variable.modeltype
        eq_parameters = deepcopy(variable.parameters)
        own = isinstance(eq_modeltype, Imputer)
        if not draws(eq_modeltype):
            eq_parameters["donate_list"] = []
        if own:
            #   The same model, fit to a True/False variable
            if not draws(eq_modeltype):
                eq_parameters["error"] = Parameters.ErrorDraw.pmm
        elif eq_modeltype == Variable.ModelType.Regression:
            eq_parameters["model"] = Parameters.RegressionModel.Logit
        elif eq_modeltype == Variable.ModelType.LightGBM:
            eq_parameters["parameters"] = {
                **(eq_parameters.get("parameters") or {}),
                "objective": "binary",
            }
            eq_parameters["quantiles"] = []
        else:
            raise ValueError(
                f"shared_value: pass eq_modeltype and eq_parameters for {eq_modeltype}"
            )
    copy_partner = (
        nw.when((r == 2) & nw.col(pbase) & eq & own_base)
        .then(_partner_value(g, group, v))
        .otherwise(nw.col(v))
        .alias(v)
    )
    draw_same = Variable(
        impute_var=same,
        model=eq_model if eq_model is not None else with_feature(variable.model),
        modeltype=eq_modeltype,
        parameters=eq_parameters,
        By=variable.By,
        within_unit=False,
        sample=Variable.Sample(
            Where=_and(base, ~nw.col(same).is_null() | ((r == 2) & nw.col(pbase))),
            Where_impute=(r == 2) & nw.col(pbase),
        ),
        transforms=Variable.Transforms(pre=refresh_pbase, post=copy_partner),
        #   Never its own current value (a stale draw for the recipients)
        predictors=Variable.Predictors(exclude=[v]),
    )
    draw_same.group_refresh = [v]

    #   C: the second member, when not the same
    draw_rest = deepcopy(variable)
    draw_rest.within_unit = False
    draw_rest.model = with_feature(variable.model)
    draw_rest.sample = draw_rest.sample.with_Where(
        _and(
            base,
            (r.is_null() & nw.col(pobs) & ~(nw.col(pbase) & (nw.col(v) == _partner_value(g, group, v))))
            | (r == 2),
        )
    ).with_Where_impute(
        _and(draw_rest.sample.Where_impute_original, (r == 2) & (~nw.col(pbase) | ~eq))
    )
    drop = Variable.PrePost.Function(
        _drop_columns, parameters={"columns": [role, first, pobs, pbase, same]}
    )
    draw_rest.transforms = Variable.Transforms(
        pre=[refresh_pbase] + list(variable.transforms.pre),
        post=list(variable.transforms.post),
        post_finalize=list(variable.transforms.post_finalize) + [drop],
    )
    #   (for SRMI.validate(), which hides more of them)
    draw_first.roles = {"group": group, "where": base}
    return df, [draw_first, draw_same, draw_rest]


def _first_missing_column(v: str) -> str:
    return f"___alone_{v}___"


def first_missing(df, groups: dict[str, Group], group: str, v: str):
    """first_alone()'s column: the first of the group's members whose values are missing in df."""
    idx = groups[group].index_columns(group)
    df = nw.from_native(df).lazy().collect()
    df = df.with_columns(groups[group].index_exprs(group)).with_row_index("___r___")
    row = nw.when(nw.col(v).is_null()).then(nw.col("___r___"))
    return (
        df.with_columns(
            (
                nw.col(v).is_null()
                & (nw.col("___r___") == row.min().over(*idx))
                & (row.max().over(*idx) > row.min().over(*idx))
            )
            .fill_null(False)
            .alias(_first_missing_column(v))
        )
        .drop("___r___")
        .to_native()
    )


def first_alone(df, variable, groups: dict[str, Group], group: str):
    """
    Split a variable in two, for a group where several members' values are
    missing: the first of them is drawn by a model without the others' values
    of it (there are none, only the last iteration's draws), then everyone
    else by the usual one. Both are fit to every donor.

    Returns (df, [first, rest]).
    """
    from copy import deepcopy

    from .variable import Variable

    v = variable.impute_var
    df = first_missing(df, groups, group, v)
    flag = _first_missing_column(v)

    def only(copy, who):
        where = copy.sample.Where_impute_original
        copy.sample = copy.sample.with_Where_impute(who if where is None else where & who)
        return copy

    first = only(deepcopy(variable), nw.col(flag))
    first.within_unit = False
    first.predictors = first.predictors.with_exclude(
        list(first.predictors.exclude) + features_of(groups, v)
    )
    rest = only(deepcopy(variable), ~nw.col(flag))
    rest.transforms.post_finalize.append(
        Variable.PrePost.Function(_drop_columns, parameters={"columns": [flag]})
    )
    first.roles = {"group": group, "alone": True}
    return df, [first, rest]


def _drop_columns(df, columns: list[str]):
    return nw.from_native(df).drop(columns, strict=False).to_native()


def detect_shared_values(
    df,
    groups: dict[str, Group],
    group: str,
    variables: list[str],
    threshold: float = 0.2,
    min_pairs: int = 30,
):
    """
    Which variables pair members often hold at exactly the same value -
    candidates for shared_value. Among pairs where both reported a nonzero
    value: the share identical, against chance (two reported values drawn
    at random being equal - high for heaped values like 1000).

    Parameters
    ----------
    df : IntoFrameT
        The data, before imputation.
    groups : dict[str, Group]
        The groups you pass to SRMI.
    group : str
        The pair group to check (from Group.pairs()).
    variables : list[str]
        The amounts to check.
    threshold : float, optional
        How far share_same must exceed chance to count as shared. By
        default 0.2.
    min_pairs : int, optional
        The fewest pairs needed to call a variable shared. By default 30.

    Returns
    -------
    pl.DataFrame
        One row per variable: pairs, share_same, chance, excess
        (share_same - chance) and shared (pairs >= min_pairs and
        excess >= threshold).
    """
    g = groups[group]
    idx = g.index_columns(group)
    df = nw.from_native(df).lazy().with_columns(g.index_exprs(group))
    rows = []
    for v in variables:
        held = df.filter(~nw.col(v).is_null() & (nw.col(v) != 0)).select(idx + [v])
        pairs = (
            held.group_by(idx)
            .agg(nw.len().alias("n"), nw.col(v).min().alias("lo"), nw.col(v).max().alias("hi"))
            .filter(nw.col("n") == 2)
            .select(nw.len().alias("pairs"), (nw.col("lo") == nw.col("hi")).mean().alias("share"))
            .collect()
            .rows(named=True)[0]
        )
        chance = (
            held.group_by(v)
            .agg(nw.len().alias("k"))
            .select(((nw.col("k") / nw.col("k").sum()) ** 2).sum())
            .collect()
            .item()
        )
        rows.append((v, pairs["pairs"], pairs["share"], chance))
    out = pl.DataFrame(
        rows, schema=["variable", "pairs", "share_same", "chance"], orient="row"
    ).with_columns((pl.col("share_same") - pl.col("chance")).alias("excess"))
    out = out.with_columns(
        ((pl.col("pairs") >= min_pairs) & (pl.col("excess") >= threshold)).alias("shared")
    )
    logger.info(f"Shared values within {group!r}:\n{out}")
    return out
