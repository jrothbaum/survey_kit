"""
Random intercepts for separate sets of nested groups, such as occupation within
major occupation, and industry within major industry:

    r_i = v_1[g_1(i)] + v_2[g_2(i)] + ... + e_i

Each v_s is the total effect of one set, with the model in random_intercepts.py.
Given the others, its posterior is that module's exact one, so this is a Gibbs
sampler with one step for each set. Separate sets overlap (most nurses are in
health care), which has to be sorted out by estimating them together: fitting
one and then the other would count what they share twice.

CrossedGroups has the methods of NestedGroups that Impute uses, so a model
doesn't need to know which one it has.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from .group_sets import group_columns, group_sets
from .random_intercepts import (
    LogitMixedDraws,
    NestedGroups,
    RandomInterceptFit,
    _conditionals,
    _draw_beta_and_v,
    _draw_v,
    _draw_v_from,
    _finest_sums,
    _interweave_scales,
    _interweave_scales_from,
    _level_variance_draw,
    _PolyaGammaSampler,
    _posterior_moments,
    _upward,
    _upward_from_nodes,
    draw_random_intercepts,
    encode_nested_groups,
    fit_random_intercepts,
    logit_mixed_gibbs,
)

#   Sweeps to estimate the variances: before the ones that count (from scratch,
#       or from an earlier fit), and the ones that do
_BURN_COLD, _BURN_WARM, _KEEP = 100, 20, 200
_MAX_PASSES = 500


@dataclass
class CrossedGroups:
    """
    sets : each set's NestedGroups
    cells : each donor row's combination of the sets' smallest groups. Rows in
        one have the same effects, so only sums over them are needed
    cell_sets : sets, with the cells as the donor rows
    df_rows : the donors' and then the recipients' group columns
    """

    sets: list[NestedGroups]
    cells: np.ndarray
    cell_sets: list[NestedGroups]
    df_rows: pl.DataFrame

    @property
    def all_sets(self) -> list[NestedGroups]:
        return self.sets

    def total_impute(self, v: list[list[np.ndarray]]) -> np.ndarray:
        """Each recipient's total effect."""
        return sum(g.total_impute(v_s) for g, v_s in zip(self.sets, v))

    def finest(self, v: list[list[np.ndarray]]) -> list[np.ndarray]:
        return [v_s[-1] for v_s in v]

    def finest_from_rows(self, total: np.ndarray) -> list[np.ndarray]:
        """Effects for each set that add up to the donors' totals (as close as they can)."""
        rest = np.bincount(self.cells, weights=total) / np.bincount(self.cells)
        out = [np.zeros(g.n_nodes[-1]) for g in self.sets]
        for _ in range(20):
            for g, v in zip(self.cell_sets, out):
                codes = g.codes_model[-1]
                n = np.bincount(codes, minlength=len(v))
                step = np.bincount(codes, weights=rest, minlength=len(v)) / np.maximum(n, 1)
                v += step
                rest = rest - step[codes]
        return out

    def by_group(self, fit: CrossedFit, name: str) -> pl.DataFrame:
        """Each combination of the groups, with its total posterior mean effect in name."""
        total = np.concatenate([fit.total_model(self), self.total_impute([p.mean_v for p in fit.parts])])
        return self.df_rows.with_columns(pl.Series(name, total)).unique(self.df_rows.columns, maintain_order=True)


@dataclass
class CrossedFit:
    """A RandomInterceptFit for each set. chain is where the sampler was: (effects, variances, residual variance)."""

    parts: list[RandomInterceptFit]
    sigma2_e: float
    n_iter: int
    converged: bool
    chain: tuple = field(default=())

    @property
    def sigma2(self) -> np.ndarray:
        return np.concatenate([p.sigma2 for p in self.parts])

    def total_model(self, groups: CrossedGroups) -> np.ndarray:
        """Posterior mean of each donor row's total effect."""
        return sum(p.total_model(g) for p, g in zip(self.parts, groups.sets))


def encode_groups(df_donors: pl.DataFrame, df_recipients: pl.DataFrame, group_levels) -> NestedGroups | CrossedGroups:
    """NestedGroups for one set of groups, and CrossedGroups for more than one."""
    sets = [encode_nested_groups(df_donors, df_recipients, levels) for levels in group_sets(group_levels)]
    if len(sets) == 1:
        return sets[0]
    cells = np.zeros(df_donors.height, dtype=np.int64)
    for g in sets:
        cells = np.unique(cells * g.n_nodes[-1] + g.codes_model[-1], return_inverse=True)[1].ravel()
    first = np.unique(cells, return_index=True)[1]
    columns = group_columns(group_levels)
    return CrossedGroups(
        sets=sets,
        cells=cells,
        cell_sets=[replace(g, codes_model=[codes[first] for codes in g.codes_model]) for g in sets],
        df_rows=pl.concat([df_donors.select(columns), df_recipients.select(columns)], how="vertical_relaxed"),
    )


def fit_intercepts(groups, resid, weight, rng, variance_ratio_k=None, init=None):
    """fit_random_intercepts(), for one set of groups or more."""
    if isinstance(groups, CrossedGroups):
        return _fit(groups, resid, weight, rng, variance_ratio_k, init)
    return fit_random_intercepts(groups, resid, weight, variance_ratio_k=variance_ratio_k, init=init)


def draw_intercepts(groups, resid, weight, fit, rng, variance_ratio_k=None) -> tuple[list, np.ndarray]:
    """draw_random_intercepts() with drawn variances, for one set of groups or more: (effects, variances)."""
    if isinstance(groups, CrossedGroups):
        v, sigma2, _ = _sweeps(groups, _Cells(groups, resid, weight), fit.chain, rng, variance_ratio_k, n=50)
        return v, np.concatenate(sigma2)
    v, sigma2, _ = draw_random_intercepts(
        groups, resid, weight, fit, rng=rng, draw_variances=True, fixed_sigma2_e=False,
        variance_ratio_k=variance_ratio_k,
    )  # fmt: skip
    return v, sigma2


class _Cells:
    """The donors' sums over each cell, for a target."""

    def __init__(self, groups: CrossedGroups, resid: np.ndarray, weight: np.ndarray):
        self.weight = np.bincount(groups.cells, weights=weight)
        self.mean = np.bincount(groups.cells, weights=weight * resid) / self.weight
        #   (what's within cells, which no group explains)
        self.within = float(np.sum(weight * (resid - self.mean[groups.cells]) ** 2))
        self.n_rows = len(resid)
        self.variance = max(float(np.average((resid - np.average(resid, weights=weight)) ** 2, weights=weight)), 1e-12)


def _own(g: NestedGroups, v: list[np.ndarray]) -> np.ndarray:
    return v[-1][g.codes_model[-1]]


def _sweeps(groups, cells, chain, rng, variance_ratio_k, n, record=None):
    """n sweeps of the sampler from chain, and where it ended."""
    v, sigma2, s2e = [list(v_s) for v_s in chain[0]], list(chain[1]), chain[2]
    floor = 1e-10 * cells.variance
    total = sum(_own(g, v_s) for g, v_s in zip(groups.cell_sets, v))
    for _ in range(n):
        for s, g in enumerate(groups.cell_sets):
            others = total - _own(g, v[s])
            target = cells.mean - others
            v[s] = _draw_v(g, target, cells.weight / s2e, sigma2[s], rng)
            if variance_ratio_k is None:
                sigma2[s] = _level_variance_draw(g, v[s], sigma2[s], rng, floor)
                #   (and again non-centered, so it can't stick near 0)
                v[s], drawn = _interweave_scales(g, v[s], target, cells.weight / s2e, sigma2[s], rng)
                sigma2[s] = np.maximum(drawn, floor)
            total = others + _own(g, v[s])
        ss = cells.within + float(np.sum(cells.weight * (cells.mean - total) ** 2))
        s2e = max(ss / rng.chisquare(max(cells.n_rows - 1, 1)), floor)
        if variance_ratio_k is not None:
            sigma2 = [np.full(g.n_levels, s2e / variance_ratio_k) for g in groups.sets]
        if record is not None:
            record.append(np.concatenate([*sigma2, [s2e]]))
    return v, sigma2, s2e


def _fit(groups, resid, weight, rng, variance_ratio_k, init) -> CrossedFit:
    """The variances (their posterior medians), and the effects' posterior means given those."""
    resid, weight = np.asarray(resid, dtype=float), np.asarray(weight, dtype=float)
    cells = _Cells(groups, resid, weight)
    if init is None:
        n_levels = sum(g.n_levels for g in groups.sets)
        chain = (
            [[np.zeros(n) for n in g.n_nodes] for g in groups.sets],
            [np.full(g.n_levels, cells.variance / (2 * n_levels)) for g in groups.sets],
            cells.variance / 2,
        )
    else:
        chain = init.chain
    chain = _sweeps(groups, cells, chain, rng, variance_ratio_k, n=_BURN_COLD if init is None else _BURN_WARM)
    record = []
    chain = _sweeps(groups, cells, chain, rng, variance_ratio_k, n=_KEEP, record=record)
    *variances, s2e = np.median(record, axis=0)
    ends = np.cumsum([g.n_levels for g in groups.sets])[:-1]
    sigma2 = np.split(np.array(variances), ends)
    parts, converged = _posterior_means(groups, cells, sigma2, s2e, None if init is None else init.parts)
    return CrossedFit(parts, float(s2e), n_iter=len(record), converged=converged, chain=chain)


def _posterior_means(groups, cells, sigma2, s2e, start=None) -> tuple[list[RandomInterceptFit], bool]:
    """The effects' posterior means given the variances: each set's given the others', until they stop moving."""
    means = [[np.zeros(n) for n in g.n_nodes] if start is None else start[s].mean_v for s, g in enumerate(groups.sets)]
    variances = [[] for _ in means]
    total = sum(_own(g, m) for g, m in zip(groups.cell_sets, means))
    converged = False
    for _ in range(_MAX_PASSES):
        before = total
        for s, g in enumerate(groups.cell_sets):
            others = total - _own(g, means[s])
            P, h = _upward(g, cells.mean - others, cells.weight / s2e, sigma2[s])
            means[s], variances[s], _ = _posterior_moments(g, *_conditionals(P, h, sigma2[s]))
            total = others + _own(g, means[s])
        if np.max(np.abs(total - before)) < 1e-6 * np.sqrt(cells.variance):
            converged = True
            break
    return [
        RandomInterceptFit(sigma2=sigma2[s], sigma2_e=s2e, mean_v=means[s], var_v=variances[s], converged=converged)
        for s in range(len(means))
    ], converged


def fit_linear(groups: CrossedGroups, X, y, weight, rng, variance_ratio_k=None) -> tuple[np.ndarray, CrossedFit, int]:
    """
    A regression with the sets' effects: weighted least squares for beta, net
    of the effects, and the effects (unweighted) for what it leaves, until
    neither moves, with the variances re-estimated in between.
    """
    root = np.sqrt(weight)
    solve = np.linalg.pinv(X * root[:, None]) * root[None, :]
    ones = np.ones(len(y))
    beta, fit, n_steps = solve @ y, None, 0
    for _ in range(4):
        fit = _fit(groups, y - X @ beta, ones, rng, variance_ratio_k, fit)
        sigma2 = [p.sigma2 for p in fit.parts]
        for _ in range(_MAX_PASSES):
            n_steps += 1
            u = fit.total_model(groups)
            beta_new = solve @ (y - (u - u.mean()))
            done = np.max(np.abs(beta_new - beta)) < 1e-7 * (1 + np.max(np.abs(beta)))
            beta = beta_new
            fit.parts, fit.converged = _posterior_means(
                groups, _Cells(groups, y - X @ beta, ones), sigma2, fit.sigma2_e, fit.parts
            )
            if done:
                break
    return beta, fit, n_steps


def logit_gibbs(groups, X, y, weight, rng, **settings) -> LogitMixedDraws:
    """logit_mixed_gibbs(), for one set of groups or more (then X has to be only a constant)."""
    if isinstance(groups, CrossedGroups):
        return _logit(groups, y, weight, rng, **settings)
    return logit_mixed_gibbs(groups, X, y, weight, rng, **settings)


def _logit(
    groups, y, weight, rng, variance_ratio_k=None, init_v_finest=None, init_sigma2=None, n_burn=300, n_keep=300,
    offset=None, n_row_draws=0, draw_variances=True,
) -> LogitMixedDraws:  # fmt: skip
    """logit_mixed_gibbs() with a step for each set. The constant is drawn with a different one in each sweep."""
    sets, cells = groups.cell_sets, groups.cells
    n_sets, n_cells = len(sets), int(cells.max()) + 1
    y, weight = np.asarray(y, dtype=float), np.asarray(weight, dtype=float)
    offset = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float)
    kappa = weight * (y - 0.5)
    if variance_ratio_k is not None:
        sigma2 = [np.full(g.n_levels, 1.0 / variance_ratio_k) for g in sets]
    elif init_sigma2 is not None:
        sigma2 = np.split(np.asarray(init_sigma2, dtype=float), np.cumsum([g.n_levels for g in sets])[:-1])
    else:
        sigma2 = [np.ones(g.n_levels) for g in sets]
    start = [np.zeros(g.n_nodes[-1]) for g in sets] if init_v_finest is None else init_v_finest
    own = [v_s[g.codes_model[-1]] for g, v_s in zip(sets, start)]
    v = [None] * n_sets
    beta = np.zeros(1)

    keep_at = set(n_burn + np.linspace(0, n_keep - 1, n_row_draws).round().astype(int)) if n_row_draws else set()
    row_draws = []
    sums = [[np.zeros(n) for n in g.n_nodes] for g in sets]
    squares = [[np.zeros(n) for n in g.n_nodes] for g in sets]
    sum_beta, sum_sigma2 = np.zeros(1), np.zeros(sum(g.n_levels for g in sets))
    pg = _PolyaGammaSampler(weight, rng)
    blas_limit = threadpool_limits(limits=1, user_api="blas")
    try:
        for sweep in range(n_burn + n_keep):
            omega = np.maximum(pg.draw(offset + (beta[0] + sum(own))[cells]), 1e-12)
            P = np.bincount(cells, weights=omega, minlength=n_cells)
            h = np.bincount(cells, weights=kappa - omega * offset, minlength=n_cells)
            for step in range(n_sets):
                s = (sweep + step) % n_sets
                g = sets[s]
                others = sum(own[o] for o in range(n_sets) if o != s)
                target = h / P - others
                P_f, h_f = _finest_sums(g, P, target)
                if step == 0:
                    beta, v[s] = _draw_beta_and_v(
                        g, np.array([[P_f.sum()]]), np.array([h_f.sum()]), P_f[:, None], P_f, h_f, sigma2[s], rng
                    )
                    h_f = h_f - P_f * beta[0]
                else:
                    h_f = h_f - P_f * beta[0]
                    v[s] = _draw_v_from(g, *_upward_from_nodes(g, P_f, h_f, sigma2[s]), sigma2[s], rng)
                if variance_ratio_k is None and (draw_variances or sweep < n_burn):
                    sigma2[s] = _level_variance_draw(g, v[s], sigma2[s], rng, 1e-10)
                    v[s], sigma2[s] = _interweave_scales_from(g, v[s], P_f, h_f, sigma2[s], rng)
                own[s] = _own(g, v[s])
            if sweep in keep_at:
                row_draws.append((beta[0] + sum(own))[cells])
            if sweep >= n_burn:
                for s in range(n_sets):
                    for level_i, value in enumerate(v[s]):
                        sums[s][level_i] += value
                        squares[s][level_i] += value**2
                sum_beta += beta
                sum_sigma2 += np.concatenate(sigma2)
    finally:
        pg.close()
        blas_limit.restore_original_limits()

    estimates = np.split(sum_sigma2 / n_keep, np.cumsum([g.n_levels for g in sets])[:-1])
    parts = []
    for s in range(n_sets):
        mean_v = [total / n_keep for total in sums[s]]
        var_v = [np.maximum(q / n_keep - m**2, 0.0) for q, m in zip(squares[s], mean_v)]
        parts.append(RandomInterceptFit(estimates[s], 1.0, mean_v, var_v, n_burn + n_keep, True))
    return LogitMixedDraws(
        beta=sum_beta / n_keep,
        fit=CrossedFit(parts, 1.0, n_iter=n_burn + n_keep, converged=True),
        v_draw=v,
        sigma2_draw=np.concatenate(sigma2),
        beta_draw=beta.copy(),
        row_draws=np.column_stack(row_draws) if row_draws else None,
    )
