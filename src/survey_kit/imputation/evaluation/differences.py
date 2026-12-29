"""
Validation.differences(): which relationships differ between the reported and the imputed answers.

Every column is compared with every imputed variable, for the person, their partner and
the other members of their groups. A column is split into groups of people (its
values, or fifths of a number), and in each one the average of the reported answers
is compared with the average of the imputed ones. So its values don't need an order,
and the relationship doesn't have to be a straight line.

A difference isn't necessarily a problem: that's for whoever reads the list. It could be
a predictor that a model doesn't have, or a total that wasn't recalculated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy import sparse

if TYPE_CHECKING:
    from .validation import Validation

_ROW = "___rownumber"
_TEXT = (pl.String, pl.Categorical, pl.Enum)
#   A number with more values than this is split into fifths. Otherwise each value's a group
MAX_VALUES = 25
#   Smaller groups say little
MIN_PEOPLE = 50
#   How far off a group has to be to be listed, in standard errors
MIN_ERROR = 3


def find(
    check: Validation, df: pl.DataFrame, columns: list[str], categorical: list[str], variables: list[str], whose: list[str]
) -> pl.DataFrame:
    """df: a row for each of the rows of check._reported(), in its order, with the columns."""
    reported = check._reported()
    files = [reported, *check._completed()]
    weight, cluster = reported["___weight___"].to_numpy(), reported["___cluster___"].to_numpy()
    names = [name for name, kind in check.kinds.items() if kind != "category"]
    scores = {name: [_score(check, name, file, reported) for file in files] for name in names if name in variables}
    links = {name: link for name, link in {"": None, **_others(check, reported)}.items() if name in whose}

    def values(file: pl.DataFrame, name: str) -> pl.Series:
        return file[name].cast(pl.Float64) if check.kinds[name] == "number" else file[name]

    #   The columns, for the person and the others. They're the same in every file ...
    found = []
    fixed = [split(df[name], name, name in categorical) for name in columns]
    fixed = [s for s in fixed if s is not None]
    for member, link in links.items():
        groups = [(name, label, x) for name, labels, X in fixed for label, x in _of(labels, X, link)]
        found.append((member, _join(groups), None))
    #   ... but the imputed answers aren't
    for member, link in links.items():
        each = [[] for _ in files]
        for name in names:
            first = split(values(reported, name), name, check.kinds[name] != "number")
            if first is None:
                continue
            splits = [first, *(split(values(f, name), name, check.kinds[name] != "number", like=first) for f in files[1:])]
            for groups, (_, labels, X) in zip(each, splits):
                #   (only if everyone's answer is known, as the reported ones have to be)
                groups.extend((name, label, x) for label, x in _of(labels, X, link))
        found.append((member, _join(each[0]), [_join(e)[1] for e in each[1:]]))

    used = _in_models(check)
    tables = []
    for member, (keys, G), imputed in found:
        if not keys:
            continue
        for name in scores:
            table = _compare(scores[name], G, imputed or [G] * (len(files) - 1), weight, cluster)
            table = pl.DataFrame({"by": [k[0] for k in keys], "group": [k[1] for k in keys], **table})
            tables.append(table.with_columns(pl.lit(name).alias("variable"), pl.lit(member).alias("whose")))
    if not tables:
        return pl.DataFrame()
    table = pl.concat(tables, how="vertical_relaxed").filter((pl.col("whose") != "") | (pl.col("by") != pl.col("variable")))
    #   The worst group for each column, and how much of the reported answers it explains
    worst = ["variable", "whose", "by"]
    table = table.with_columns(pl.col("explains").sum().over(worst)).filter(pl.col("n") >= MIN_PEOPLE)
    table = table.filter((pl.col("error").abs() >= MIN_ERROR) & pl.col("error").is_not_nan())
    table = table.sort(pl.col("error").abs(), descending=True, maintain_order=True).unique(worst, keep="first", maintain_order=True)
    in_model = [
        any(p in used.get(v, ()) for p in _names(check, member, by)) for v, member, by in table.select(worst).iter_rows()
    ]
    return table.with_columns(pl.Series("in_model", in_model, dtype=pl.Boolean)).select(
        "variable", "by", "whose", "group", "n", "reported", "imputed", "error", "explains", "in_model"
    )


# ---------------------------------------------------------------------------
#   Groups of people
# ---------------------------------------------------------------------------
def split(x: pl.Series, name: str, categorical: bool, like=None):
    """(name, labels, rows x groups matrix of 0 and 1): a column's values, or fifths of a number."""
    known = x.drop_nulls()
    if like is None and (known.is_empty() or known.n_unique() < 2):
        return None
    number = x.dtype.is_numeric() and not categorical
    if like is not None:
        labels = like[1]
        number = number and isinstance(labels[0], tuple)
    elif number and known.n_unique() > MAX_VALUES:
        #   0 is usually its own answer: none, or not asked
        cuts = [known.quantile(q) for q in (0.2, 0.4, 0.6, 0.8)] if (known == 0).mean() < 0.2 else [
            known.filter(known != 0).quantile(q) for q in (0.2, 0.4, 0.6, 0.8)
        ]  # fmt: skip
        cuts = sorted({float(c) for c in cuts})
        edges = [-np.inf, *cuts, np.inf]
        labels = [(a, b) for a, b in zip(edges, edges[1:])]
        labels = ([(0.0, 0.0)] if (known == 0).mean() >= 0.2 else []) + labels
    else:
        number = False
        counts = x.value_counts(sort=True).drop_nulls()
        counts = counts.filter(pl.col("count") >= MIN_PEOPLE).head(MAX_VALUES)
        labels = counts[x.name].to_list()
        if len(labels) < 1:
            return None
    if number:
        v = x.cast(pl.Float64).fill_null(np.nan).to_numpy()
        zero = labels[0] == (0.0, 0.0)
        columns = [
            v == 0 if (zero and i == 0) else (v > a) & (v <= b) & ~(zero & (v == 0)) for i, (a, b) in enumerate(labels)
        ]
    else:
        columns = [x.eq(value).fill_null(False).to_numpy() for value in labels]
    return name, labels, sparse.csc_matrix(np.column_stack(columns).astype(np.float32))


def _label(label) -> str:
    if not isinstance(label, tuple):
        return f"{label:g}" if isinstance(label, float) else str(label)
    a, b = label
    if a == b:
        return "0"
    return f"up to {b:,.6g}" if a == -np.inf else f"over {a:,.6g}" if b == np.inf else f"{a:,.6g} to {b:,.6g}"


def _of(labels: list, X, link):
    """Each group's people. With a link: those with another member who's in it."""
    if link is not None:
        X = (link @ X).tocsc()
        X.data = np.minimum(X.data, 1)
    return [(_label(label), X[:, [i]]) for i, label in enumerate(labels)]


def _join(groups: list) -> tuple[list[tuple[str, str]], sparse.csc_matrix | None]:
    return [g[:2] for g in groups], sparse.hstack([g[2] for g in groups], format="csc") if groups else None


def _others(check: Validation, rows: pl.DataFrame) -> dict:
    """For each of the SRMI's groups, which rows are other members of a row's: rows x rows."""
    from .validation import _with_index

    links, out = {}, {}
    groups = check.srmi.groups
    df = _with_index(rows, groups)
    for name, group in groups.items():
        index = df.select(pl.struct(group.index_columns(name)).rank("dense").alias("i"))["i"].to_numpy().astype(int) - 1
        S = sparse.csr_matrix((np.ones(len(index), dtype=np.float32), (np.arange(len(index)), index)))
        link = (S @ S.T).tocsr()
        link.setdiag(0)
        link.eliminate_zeros()
        links[name] = link
    #   The smallest groups first, and not one that's the same (if e.g. every household's a couple)
    for name, link in sorted(reversed(links.items()), key=lambda item: item[1].nnz):
        if link.nnz and not any(link.nnz == o.nnz and (link != o).nnz == 0 for o in out.values()):
            out[name] = link
    return out


# ---------------------------------------------------------------------------
#   The averages
# ---------------------------------------------------------------------------
def _score(check: Validation, name: str, file: pl.DataFrame, reported: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    (the answer, whether there's one). A yes is 1. A number is its percentile among the
    reported ones, so that a few large amounts don't decide it, among people who have some.
    """
    x, true = file[name], reported[name]
    order = check._order(name)
    if order is not None:
        x, true = (s.cast(order).to_physical() for s in (x, true))
    x, true = x.cast(pl.Float64), true.cast(pl.Float64)
    if check.kinds[name] == "yes/no":
        return x.fill_null(0).to_numpy(), x.is_not_null().to_numpy()
    if (skip := check.skips.get(name)) is not None:
        x, true = (s.to_frame("x").select(pl.when(pl.col("x") != float(skip)).then("x"))["x"] for s in (x, true))
    values = np.sort(true.drop_nulls().to_numpy())
    v = x.fill_null(0).to_numpy()
    percentile = (np.searchsorted(values, v, "left") + np.searchsorted(values, v, "right")) / (2 * max(1, len(values)))
    return percentile, x.is_not_null().to_numpy()


def _compare(scores: list, G, imputed: list, w: np.ndarray, cluster: np.ndarray) -> dict[str, np.ndarray]:
    """For each group: how far the imputed average is from the reported one, more than it is for everyone."""
    y, k = scores[0]
    a = w * k
    if not a.sum() > 0:
        n = G.shape[1]
        nothing = {c: np.full(n, np.nan) for c in ("reported", "imputed", "error", "explains")}
        return {"n": np.zeros(n, dtype=np.int64), **nothing}
    with np.errstate(invalid="ignore", divide="ignore"):
        total, n = G.T @ a, (G.T @ k.astype(float)).astype(np.int64)
        overall = (a * y).sum() / a.sum()
        mean = G.T @ (a * y) / total
        spread = (a * (y - overall) ** 2).sum() / a.sum()
        explains = np.nan_to_num(total / a.sum() * (mean - overall) ** 2 / spread)
        means, everyone, weights = [], [], []
        for (yi, ki), Gi in zip(scores[1:], imputed):
            b = w * ki
            weights.append(Gi.T @ b)
            means.append(Gi.T @ (b * yi) / weights[-1])
            everyone.append((b * yi).sum() / b.sum())
        average = np.mean(means, axis=0)
        off = (average - np.mean(everyone)) - (mean - overall)
        #   Quickly, as if everyone was on their own, and then the ones that could matter by household
        squares = G.T @ (a**2 * (y - overall) ** 2) / total**2
        error = off / np.sqrt(squares)
    error[~np.isfinite(error)] = np.nan
    look = np.flatnonzero((n >= MIN_PEOPLE) & (np.abs(np.nan_to_num(error)) > MIN_ERROR / 2))
    m = len(means)
    units = np.unique(cluster, return_inverse=True)[1]
    for g in look:
        def part(Gx, yx, bx, mu, size, mu_all):
            inside = np.asarray(Gx[:, [g]].todense()).ravel()
            return inside * bx * (yx - mu) / size - bx * (yx - mu_all) / bx.sum()

        u = -part(G, y, a, mean[g], total[g], overall)
        for (yi, ki), Gi, mu, size, all_ in zip(scores[1:], imputed, means, weights, everyone):
            if size[g] > 0:
                u += part(Gi, yi, w * ki, mu[g], size[g], all_) / m
        between = np.nanvar([x[g] for x in means], ddof=1) / m if m > 1 else 0
        se = np.sqrt((np.bincount(units, weights=u) ** 2).sum() + between)
        #   (a few people who all said the same have almost none)
        least = np.sqrt(max(mean[g] * (1 - mean[g]), 1 / max(1, n[g])) / max(1, n[g]))
        error[g] = off[g] / max(se, 0.5 * least)
    quick = np.ones(len(error), dtype=bool)
    quick[look] = False
    error[quick] = np.nan
    return dict(n=n, reported=mean, imputed=average, error=error, explains=explains)


def _in_models(check: Validation) -> dict[str, set[str]]:
    from ..srmi import _model_predictors

    used = {}
    for v in check.srmi.variables:
        levels = (v.parameters or {}).get("group_levels") or []
        levels = [levels] if isinstance(levels, str) else levels
        flat = [c for level in levels for c in ([level] if isinstance(level, str) else level)]
        used.setdefault(v.impute_var, set()).update(_model_predictors(v)[0], flat)
    return used


def _names(check: Validation, whose: str, by: str) -> list[str]:
    """What a model would call it."""
    if not whose:
        return [by]
    group = check.srmi.groups[whose]
    return [group.others_name(whose, by), f"{group._start(whose)}{by}"]
