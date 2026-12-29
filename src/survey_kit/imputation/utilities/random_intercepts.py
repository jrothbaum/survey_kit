"""
Nested random intercepts for group_levels (Parameters.Regression()/
RandomForest()/XGBoost()/CatBoost()/SklearnModel()).

The model, for a target r (the fixed-part residual, see Impute._run_regression)
and nested grouping levels 1..L (coarsest to finest, e.g. state -> county ->
household):

    r_i = u_1[g_1(i)] + u_2[g_2(i)] + ... + u_L[g_L(i)] + e_i
    u_l[j] ~ N(0, sigma2_l)  independently
    e_i    ~ N(0, sigma2_e / w_i)

Level l's groups are the unique combinations of group_levels[:l+1], so a
county id only needs to be unique within its state.

Nested intercepts form a tree. Write v_l = u_1 + ... + u_l for a node's
cumulative effect, so v_l = v_{l-1}[parent] + u_l. That is a Gaussian
random walk down the tree, observed with noise at the leaves (the rows). So
the posterior of every intercept given the variance components is exact
and cheap: one upward pass collects each subtree's information and one
downward pass smooths it. This is the Kalman-smoother recursion on a tree.
Everything is a few np.bincount calls per level - no matrices are formed.

That gives:
  - fit_random_intercepts: maximum-likelihood variance components via EM,
    with an exact E-step (posterior means, variances and parent covariances
    from the recursion), and each intercept's posterior mean (the BLUP).
  - draw_random_intercepts: a draw of every intercept from its posterior
    (forward filter, backward sample: exact, not an approximation). For
    proper multiple imputation it can also draw the variance components:
    a short blocked Gibbs chain alternating intercepts | variances (exact)
    and variances | intercepts (scaled inverse chi-square, uniform prior on
    each standard deviation - Gelman 2006), started at the EM estimate.

For a binary outcome (Logit), logit_mixed_gibbs samples the logistic model
with the same tree machinery: Polya-Gamma data augmentation makes it
Gaussian given the augmentation draws (needs the optional polyagamma
package). PQL, which this replaced, underestimates the group variances
badly when the clusters are small (households).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from ...orchestration.config import Config

#   Gibbs chain lengths for the binary (logit) group effects, per SRMI
#       iteration: burn-in from scratch, or warm-started from the last
#       iteration's intercepts; sweeps kept for the donors' posterior mean
#       intercepts; and the posterior draws a Monte Carlo EM step averages
GIBBS_BURN_COLD = 150
GIBBS_BURN_WARM = 30
GIBBS_KEEP = 40
GIBBS_MCEM_DRAWS = 10


def gibbs_burn_in(warm: bool) -> int:
    return GIBBS_BURN_WARM if warm else GIBBS_BURN_COLD


#   EM at the zero boundary (see _snap_near_zero): a level's
#       variance under this share of the total variance is "near zero"...
_NEAR_ZERO_SHARE = 1e-3
#   ...and "stable" when one step moves it by less than this share
_NEAR_ZERO_STEP = 1e-6


@dataclass
class NestedGroups:
    """
    Integer codes for nested group_levels, shared by the donor (model) and
    recipient (impute) rows.

    codes_model[l] / codes_impute[l] : level-l node of each row
    parent[l] : for each level-l node, its level-(l-1) node (None for l=0)
    n_nodes[l] : number of level-l nodes (donor- and recipient-only alike)
    has_data[l] : True for level-l nodes with at least one donor row
    df_finest_keys : one row per finest-level node, in code order, with the
        group_levels columns - for handing intercepts back keyed by group
    """

    group_levels: list[str]
    codes_model: list[np.ndarray]
    codes_impute: list[np.ndarray]
    parent: list[np.ndarray | None]
    n_nodes: list[int]
    has_data: list[np.ndarray]
    df_finest_keys: pl.DataFrame

    @property
    def n_levels(self) -> int:
        return len(self.group_levels)

    #   The same methods as CrossedGroups (crossed_intercepts.py), for more than
    #       one set of groups

    @property
    def all_sets(self) -> list[NestedGroups]:
        return [self]

    def total_impute(self, v: list[np.ndarray]) -> np.ndarray:
        """Each recipient's total intercept."""
        return v[-1][self.codes_impute[-1]]

    def finest(self, v: list[np.ndarray]) -> np.ndarray:
        return v[-1]

    def finest_from_rows(self, total: np.ndarray) -> np.ndarray:
        """The finest nodes' intercepts, from the donor rows'."""
        out = np.zeros(self.n_nodes[-1])
        out[self.codes_model[-1]] = total
        return out

    def by_group(self, fit: RandomInterceptFit, name: str) -> pl.DataFrame:
        """intercepts_by_group() for a fit's posterior means."""
        return intercepts_by_group(self, fit.mean_v[-1], name)

    def parent_matrix(self, level_i: int):
        """Sparse (level-(l-1) nodes x level-l nodes) indicator, cached."""
        cache = self.__dict__.setdefault("_parent_matrices", {})
        if level_i not in cache:
            from scipy.sparse import csr_matrix

            n = self.n_nodes[level_i]
            cache[level_i] = csr_matrix(
                (np.ones(n), (self.parent[level_i], np.arange(n))),
                shape=(self.n_nodes[level_i - 1], n),
            )
        return cache[level_i]

    def finest_ancestors(self) -> list[np.ndarray]:
        """For each level, every finest node's ancestor at that level, cached."""
        cache = self.__dict__.setdefault("_finest_ancestors", [])
        if not cache:
            last = self.n_levels - 1
            anc = [None] * self.n_levels
            anc[last] = np.arange(self.n_nodes[last])
            for level_i in range(last, 0, -1):
                anc[level_i - 1] = self.parent[level_i][anc[level_i]]
            cache.extend(anc)
        return cache

    def finest_matrix(self):
        """Sparse (finest nodes x donor rows) indicator, cached."""
        cache = self.__dict__.setdefault("_finest_matrix", [])
        if not cache:
            from scipy.sparse import csr_matrix

            codes = self.codes_model[-1]
            cache.append(
                csr_matrix(
                    (np.ones(len(codes)), (codes, np.arange(len(codes)))),
                    shape=(self.n_nodes[-1], len(codes)),
                )
            )
        return cache[0]


@dataclass
class RandomInterceptFit:
    """
    sigma2 : per-level variance components
    sigma2_e : residual variance (1 for a logit fit, which has none)
    mean_v / var_v : posterior mean/variance of each node's CUMULATIVE
        effect v_l (sum of its own and all coarser levels' intercepts)
    """

    sigma2: np.ndarray
    sigma2_e: float
    mean_v: list[np.ndarray] = field(default_factory=list)
    var_v: list[np.ndarray] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False

    def total_model(self, groups: NestedGroups) -> np.ndarray:
        """Posterior mean of each donor row's total intercept."""
        return self.mean_v[-1][groups.codes_model[-1]]


def encode_nested_groups(
    df_model_groups: pl.DataFrame,
    df_impute_groups: pl.DataFrame,
    group_levels: list[str],
) -> NestedGroups:
    """
    Code each level's nodes (unique combinations of group_levels[:l+1])
    across donors and recipients together, so a recipient in a group with
    donors gets that group's code, and one in a group with none gets a code
    of its own (with no data - its intercept is drawn from the prior).
    Missing values are a group: they're real ones, because groups that are
    still to be imputed aren't used (Variable.exclude_variables_from_models).
    """
    n_model = df_model_groups.height
    df_all = pl.concat(
        [
            df_model_groups.select(group_levels),
            df_impute_groups.select(group_levels),
        ],
        how="vertical_relaxed",
    ).with_row_index("___row___")

    codes_model, codes_impute, parents, n_nodes, has_data = [], [], [], [], []
    df_keys = None
    for level_i in range(len(group_levels)):
        keys = group_levels[: level_i + 1]
        aggs = [pl.col("___row___")]
        if level_i > 0:
            aggs.append(pl.col("___parent___").first())
        df_nodes = (
            df_all.group_by(keys, maintain_order=True)
            .agg(aggs)
            .with_row_index("___code___")
        )
        codes = (
            df_nodes.select("___code___", "___row___")
            .explode("___row___")
            .sort("___row___")["___code___"]
            .to_numpy()
            .astype(np.int64)
        )
        n = df_nodes.height
        codes_model.append(codes[:n_model])
        codes_impute.append(codes[n_model:])
        parents.append(
            df_nodes["___parent___"].to_numpy().astype(np.int64)
            if level_i > 0
            else None
        )
        n_nodes.append(n)
        has_data.append(np.bincount(codes[:n_model], minlength=n) > 0)
        df_all = df_all.with_columns(pl.Series("___parent___", codes))
        df_keys = df_nodes.select(keys)

    return NestedGroups(
        group_levels=list(group_levels),
        codes_model=codes_model,
        codes_impute=codes_impute,
        parent=parents,
        n_nodes=n_nodes,
        has_data=has_data,
        df_finest_keys=df_keys,
    )


def _upward(
    groups: NestedGroups,
    resid: np.ndarray,
    prec_row: np.ndarray,
    sigma2: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Information each node's subtree carries about the node's own
    cumulative effect v_l, in information form (precision P, P * mean h).
    """
    last = groups.n_levels - 1
    P_last = np.bincount(
        groups.codes_model[last], weights=prec_row, minlength=groups.n_nodes[last]
    )
    h_last = np.bincount(
        groups.codes_model[last],
        weights=prec_row * resid,
        minlength=groups.n_nodes[last],
    )
    return _upward_from_nodes(groups, P_last, h_last, sigma2)


def _upward_from_nodes(
    groups: NestedGroups,
    P_last: np.ndarray,
    h_last: np.ndarray,
    sigma2: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    _upward from the finest nodes' (P, h). h may be 2D (nodes x columns) -
    the pass is linear in h, so several targets go up the tree at once.
    """
    n_levels = groups.n_levels
    P = [None] * n_levels
    h = [None] * n_levels
    last = n_levels - 1
    P[last] = P_last
    h[last] = h_last
    for level_i in range(last, 0, -1):
        #   Child's information about v_l, passed through
        #       v_l = v_{l-1} + u_l (u_l ~ N(0, sigma2_l)) to the parent
        scale = 1.0 / (1.0 + P[level_i] * sigma2[level_i])
        to_parent = groups.parent_matrix(level_i)
        P[level_i - 1] = to_parent @ (P[level_i] * scale)
        h_scale = scale if h[level_i].ndim == 1 else scale[:, None]
        h[level_i - 1] = to_parent @ (h[level_i] * h_scale)
    return P, h


def _conditionals(
    P: list[np.ndarray], h: list[np.ndarray], sigma2: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    v_l | v_{l-1}, data  ~  N(K_l * v_{l-1}[parent] + a_l, c_l), with
    v_0 = 0 (the fixed part has its own intercept). Returns (K, a, c).
    """
    K, a, c = [], [], []
    for level_i in range(len(P)):
        c_l = 1.0 / (P[level_i] + 1.0 / sigma2[level_i])
        K.append(c_l / sigma2[level_i])
        a.append(h[level_i] * (c_l if h[level_i].ndim == 1 else c_l[:, None]))
        c.append(c_l)
    return K, a, c


def _posterior_moments(
    groups: NestedGroups,
    K: list[np.ndarray],
    a: list[np.ndarray],
    c: list[np.ndarray],
):
    """
    Marginal posterior mean/variance of each node's v_l, and its covariance
    with its parent's v_{l-1} - the downward (smoothing) pass.
    """
    mean_v, var_v, cov_parent = [], [], []
    for level_i in range(groups.n_levels):
        if level_i == 0:
            mean_v.append(a[0].copy())
            var_v.append(c[0].copy())
            cov_parent.append(np.zeros_like(c[0]))
        else:
            parent = groups.parent[level_i]
            m_p = mean_v[level_i - 1][parent]
            s_p = var_v[level_i - 1][parent]
            mean_v.append(K[level_i] * m_p + a[level_i])
            var_v.append(K[level_i] ** 2 * s_p + c[level_i])
            cov_parent.append(K[level_i] * s_p)
    return mean_v, var_v, cov_parent


def _snap_near_zero(
    sigma2_new: np.ndarray, sigma2: np.ndarray, s2e_new: float, floor: float
) -> np.ndarray:
    """
    Set to the floor (i.e. 0) each level whose variance is near zero (under
    _NEAR_ZERO_SHARE of the total) and stable (moving under _NEAR_ZERO_STEP
    of the total per step). When the likelihood peaks at 0, EM approaches
    it only like 1/iteration, so the relative-change check never passes -
    and sigma2_e, absorbing what that level gives up, drifts with it.
    Taking the boundary value lets the rest converge at EM's usual rate.
    """
    total = s2e_new + float(np.sum(sigma2_new))
    at_zero = (sigma2_new < _NEAR_ZERO_SHARE * total) & (
        np.abs(sigma2_new - sigma2) < _NEAR_ZERO_STEP * total
    )
    return np.where(at_zero, floor, sigma2_new)


def _barely_moving(sigma2_new: np.ndarray, sigma2: np.ndarray, s2e_new: float, s2e: float) -> bool:
    """
    After the last step: it moved so little, as a share of the total variance,
    that more steps wouldn't change the estimates that matter. A variance just
    over _NEAR_ZERO_SHARE can creep for tens of thousands of them.
    """
    step = max(float(np.max(np.abs(sigma2_new - sigma2))), abs(s2e_new - s2e))
    return step < _NEAR_ZERO_STEP * (s2e_new + float(np.sum(sigma2_new)))


def fit_random_intercepts(
    groups: NestedGroups,
    resid: np.ndarray,
    weight: np.ndarray,
    sigma2_e: float | None = None,
    variance_ratio_k: float | None = None,
    init: RandomInterceptFit | None = None,
    max_iter: int = 2000,
    tol: float = 1e-7,
) -> RandomInterceptFit:
    """
    EM for the nested random-intercept model, with an exact E-step.

    Parameters
    ----------
    groups : NestedGroups
    resid : np.ndarray
        Donor rows' target for the random part (the fixed-part residual).
    weight : np.ndarray
        Donor rows' precision weights. For a continuous fit, the row weight
        rescaled to average 1 (so sigma2_e is a per-observation variance).
    sigma2_e : float | None
        None: estimate it. A number: hold it fixed.
    variance_ratio_k : float | None
        None (default): estimate each level's variance. A number: hold
        every level's variance at sigma2_e / k instead - the old fixed-k
        shrinkage, n / (n + k) for an unweighted group of n rows.
    init : RandomInterceptFit | None
        Warm start (e.g. the previous ECM step's fit).
    """
    resid = np.asarray(resid, dtype=float)
    weight = np.asarray(weight, dtype=float)
    n_levels = groups.n_levels
    estimate_e = sigma2_e is None

    var_r = float(
        np.average((resid - np.average(resid, weights=weight)) ** 2, weights=weight)
    )
    var_r = max(var_r, 1e-12)
    floor = 1e-10 * var_r

    if init is not None:
        sigma2 = init.sigma2.copy()
        s2e = init.sigma2_e if estimate_e else sigma2_e
    else:
        s2e = var_r / 2 if estimate_e else sigma2_e
        sigma2 = np.full(n_levels, var_r / (2 * n_levels))
    if variance_ratio_k is not None:
        sigma2 = np.full(n_levels, s2e / variance_ratio_k)

    #   Each step only needs the finest groups' totals, not the rows
    sum_w = weight.sum()
    w_group, wr_group = (
        np.bincount(groups.codes_model[-1], weights=x, minlength=groups.n_nodes[-1]) for x in (weight, weight * resid)
    )
    sum_wr2 = np.sum(weight * resid**2)
    converged = False
    for iteration in range(1, max_iter + 1):
        P, h = _upward_from_nodes(groups, w_group / s2e, wr_group / s2e, sigma2)
        K, a, c = _conditionals(P, h, sigma2)
        mean_v, var_v, cov_parent = _posterior_moments(groups, K, a, c)

        if estimate_e:
            m = mean_v[-1]
            s2e_new = (sum_wr2 - 2 * (wr_group @ m) + w_group @ (m**2 + var_v[-1])) / sum_w
            s2e_new = max(s2e_new, floor)
        else:
            s2e_new = s2e

        if variance_ratio_k is not None:
            sigma2_new = np.full(n_levels, s2e_new / variance_ratio_k)
        else:
            sigma2_new = np.empty(n_levels)
            for level_i in range(n_levels):
                #   E[u_l^2] for u_l = v_l - v_{l-1}, over nodes with data
                #       (a recipient-only node's posterior is its prior and
                #       carries no information about sigma2_l)
                if level_i == 0:
                    eu2 = mean_v[0] ** 2 + var_v[0]
                else:
                    parent = groups.parent[level_i]
                    eu2 = (
                        (mean_v[level_i] - mean_v[level_i - 1][parent]) ** 2
                        + var_v[level_i]
                        + var_v[level_i - 1][parent]
                        - 2 * cov_parent[level_i]
                    )
                sigma2_new[level_i] = max(
                    float(eu2[groups.has_data[level_i]].mean()), floor
                )

            sigma2_new = _snap_near_zero(sigma2_new, sigma2, s2e_new, floor)

        change = max(
            np.max(np.abs(sigma2_new - sigma2) / np.maximum(sigma2, floor)),
            abs(s2e_new - s2e) / max(s2e, floor),
        )
        barely = max_iter > 1 and _barely_moving(sigma2_new, sigma2, s2e_new, s2e)
        sigma2, s2e = sigma2_new, s2e_new
        if change < tol:
            converged = True
            break
    else:
        converged = barely

    #   Final posterior at the converged variance components
    P, h = _upward_from_nodes(groups, w_group / s2e, wr_group / s2e, sigma2)
    K, a, c = _conditionals(P, h, sigma2)
    mean_v, var_v, _ = _posterior_moments(groups, K, a, c)
    return RandomInterceptFit(
        sigma2=sigma2,
        sigma2_e=float(s2e),
        mean_v=mean_v,
        var_v=var_v,
        n_iter=iteration,
        converged=converged,
    )


def _posterior_mean_finest(
    groups: NestedGroups,
    P_last: np.ndarray,
    h_last: np.ndarray,
    sigma2: np.ndarray,
) -> np.ndarray:
    """
    Posterior mean of each finest node's total intercept, for each column
    of h_last (nodes x columns) - the BLUP operator applied to several
    targets at once.
    """
    P, h = _upward_from_nodes(groups, P_last, h_last, sigma2)
    K, a, _ = _conditionals(P, h, sigma2)
    m = a[0]
    for level_i in range(1, groups.n_levels):
        m = K[level_i][:, None] * m[groups.parent[level_i]] + a[level_i]
    return m


def fit_linear_mixed(
    groups: NestedGroups,
    X: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    sigma2_e: float | None = None,
    variance_ratio_k: float | None = None,
    init: RandomInterceptFit | None = None,
    max_iter: int = 5000,
    tol: float = 1e-7,
) -> tuple[np.ndarray, RandomInterceptFit]:
    """
    Linear mixed model y = X beta + (nested random intercepts) + e, by
    maximum likelihood: an ECM algorithm alternating
      - beta by generalized least squares given the variance components,
        solved exactly (Henderson's mixed model equations with the random
        intercepts eliminated: V^-1 a = W (a - Z BLUP(a)) / sigma2_e, and
        the BLUP operator is the tree recursion, applied to every column of
        X at once on group-level sums), and
      - one EM update of the variance components given beta.
    Alternating beta and the intercepts one at a time (backfitting) reaches
    the same solution, but slowly when the group effects are large, since
    the fixed intercept and the average group intercept trade off.

    X must include a constant column (or whatever plays its role).
    Returns (beta, fit), fit's posterior given r = y - X beta.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    weight = np.asarray(weight, dtype=float)
    p = X.shape[1]

    to_finest = groups.finest_matrix()
    WX = X * weight[:, None]
    XtWX = X.T @ WX
    XtWy = WX.T @ y
    #   Group-level sums: (finest nodes x (p + 1)), y last
    G = np.asarray(to_finest @ np.column_stack([WX, weight * y]))
    P_base = np.bincount(
        groups.codes_model[-1], weights=weight, minlength=groups.n_nodes[-1]
    )

    def _solve(A, b):
        return np.linalg.lstsq(A, b, rcond=None)[0]

    fit = init
    if fit is None:
        beta = _solve(XtWX, XtWy)
        fit = fit_random_intercepts(
            groups, y - X @ beta, weight, sigma2_e, variance_ratio_k, max_iter=1
        )
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        s2e = fit.sigma2_e
        m = _posterior_mean_finest(groups, P_base / s2e, G / s2e, fit.sigma2)
        A = XtWX - G[:, :p].T @ m[:, :p]
        b = XtWy - G[:, :p].T @ m[:, p]
        beta = _solve(A, b)
        fit_new = fit_random_intercepts(
            groups,
            y - X @ beta,
            weight,
            sigma2_e,
            variance_ratio_k,
            init=fit,
            max_iter=1,
        )
        change = max(
            np.max(
                np.abs(fit_new.sigma2 - fit.sigma2) / np.maximum(fit.sigma2, 1e-300)
            ),
            abs(fit_new.sigma2_e - fit.sigma2_e) / max(fit.sigma2_e, 1e-300),
        )
        barely = _barely_moving(fit_new.sigma2, fit.sigma2, fit_new.sigma2_e, fit.sigma2_e)
        fit = fit_new
        if change < tol:
            fit.converged = True
            break
    else:
        fit.converged = barely

    #   Final GLS beta and posterior at the converged variance components
    s2e = fit.sigma2_e
    m = _posterior_mean_finest(groups, P_base / s2e, G / s2e, fit.sigma2)
    beta = _solve(XtWX - G[:, :p].T @ m[:, :p], XtWy - G[:, :p].T @ m[:, p])
    fit = _posterior_at(groups, y - X @ beta, weight, fit)
    fit.n_iter = n_iter
    return beta, fit


def _posterior_at(
    groups: NestedGroups,
    resid: np.ndarray,
    weight: np.ndarray,
    fit: RandomInterceptFit,
) -> RandomInterceptFit:
    """fit's variance components, with the posterior recomputed for resid."""
    P, h = _upward(groups, resid, weight / fit.sigma2_e, fit.sigma2)
    K, a, c = _conditionals(P, h, fit.sigma2)
    mean_v, var_v, _ = _posterior_moments(groups, K, a, c)
    return RandomInterceptFit(
        sigma2=fit.sigma2.copy(),
        sigma2_e=fit.sigma2_e,
        mean_v=mean_v,
        var_v=var_v,
        n_iter=fit.n_iter,
        converged=fit.converged,
    )


def _draw_v(
    groups: NestedGroups,
    resid: np.ndarray,
    prec_row: np.ndarray,
    sigma2: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """One exact joint draw of every node's v_l from its posterior."""
    P, h = _upward(groups, resid, prec_row, sigma2)
    return _draw_v_from(groups, P, h, sigma2, rng)


def _finest_sums(
    groups: NestedGroups, prec_row: np.ndarray, resid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each finest node's sum of prec_row and of prec_row * resid."""
    codes, n = groups.codes_model[-1], groups.n_nodes[-1]
    return (
        np.bincount(codes, weights=prec_row, minlength=n),
        np.bincount(codes, weights=prec_row * resid, minlength=n),
    )


def _draw_v_from(
    groups: NestedGroups,
    P: list[np.ndarray],
    h: list[np.ndarray],
    sigma2: np.ndarray,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """_draw_v from the upward pass's (P, h)."""
    K, a, c = _conditionals(P, h, sigma2)
    return _draw_v_downward(groups, K, a, c, rng)


def _draw_v_downward(
    groups: NestedGroups,
    K: list[np.ndarray],
    a: list[np.ndarray],
    c: list[np.ndarray],
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """_draw_v from the conditionals (K, a, c)."""
    v = []
    for level_i in range(groups.n_levels):
        z = rng.standard_normal(groups.n_nodes[level_i])
        if level_i == 0:
            v.append(a[0] + np.sqrt(c[0]) * z)
        else:
            parent = groups.parent[level_i]
            v.append(
                K[level_i] * v[level_i - 1][parent]
                + a[level_i]
                + np.sqrt(c[level_i]) * z
            )
    return v


def _interweave_scales(
    groups: NestedGroups,
    v: list[np.ndarray],
    resid: np.ndarray,
    prec_row: np.ndarray,
    sigma2: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    ASIS (Yu & Meng 2011) step for the level variances: redraw them in the
    non-centered form u_l = a_l * std_l, with std_l = u_l / sd_l held fixed.
    resid ~ N(sum_l a_l std_l[g_l(i)], 1 / prec_row) is then a weighted
    regression on one column per level; a flat prior on a_l is the uniform
    prior on sd_l = |a_l|. Interleaved with the centered draw of the
    variances | intercepts, it keeps a Gibbs chain from sticking near 0: in
    the centered draw alone, a small variance gives small intercepts, which
    give a small variance.

    Returns (v rescaled to the new scales, the new variances). Unchanged if
    the regression is singular.
    """
    P_f, h_f = _finest_sums(groups, prec_row, resid)
    return _interweave_scales_from(groups, v, P_f, h_f, sigma2, rng)


def _interweave_scales_from(
    groups: NestedGroups,
    v: list[np.ndarray],
    P_f: np.ndarray,
    h_f: np.ndarray,
    sigma2: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    _interweave_scales from the finest nodes' sums of prec_row (P_f) and
    prec_row * resid (h_f): every row of a finest node has the same
    regressors, so the regression's cross-products are sums over nodes.
    """
    n_levels = groups.n_levels
    sd = np.sqrt(sigma2)
    u = [v[i] if i == 0 else v[i] - v[i - 1][groups.parent[i]] for i in range(n_levels)]
    std = [u[i] / sd[i] for i in range(n_levels)]
    anc = groups.finest_ancestors()
    Z = [std[i][anc[i]] for i in range(n_levels)]
    WZ = [Z_i * P_f for Z_i in Z]
    A = np.array([[WZ[i] @ Z[j] for j in range(n_levels)] for i in range(n_levels)])
    b = np.array([Z_i @ h_f for Z_i in Z])
    try:
        chol = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return v, sigma2
    a = np.linalg.solve(A, b) + np.linalg.solve(chol.T, rng.standard_normal(n_levels))
    v_new = []
    for i in range(n_levels):
        u_i = a[i] * std[i]
        v_new.append(u_i if i == 0 else v_new[i - 1][groups.parent[i]] + u_i)
    return v_new, np.maximum(a**2, 1e-10)


def _beta_gls_solve(XWX, XWz, G_x, m, rng) -> np.ndarray:
    """The GLS beta draw, given the BLUP m of [X, z] (finest nodes x p+1)."""
    p = XWX.shape[0]
    A = XWX - G_x.T @ m[:, :p]
    b = XWz - G_x.T @ m[:, p]
    chol = np.linalg.cholesky(A)
    return np.linalg.solve(A, b) + np.linalg.solve(chol.T, rng.standard_normal(p))


def _draw_beta_and_v(
    groups: NestedGroups,
    XWX: np.ndarray,
    XWz: np.ndarray,
    G_x: np.ndarray,
    P_f: np.ndarray,
    h_z: np.ndarray,
    sigma2: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    beta (intercepts integrated out), then the intercepts | beta, from one
    upward pass: it is linear in h, so the pass over each column of
    [W X, W z] gives the one over W (z - X beta) too, and P doesn't depend
    on h at all. (Column by column: gathers of 1-D arrays are much faster.)
    """
    n_levels = groups.n_levels
    p = XWX.shape[0]
    cols = [G_x[:, j] for j in range(p)] + [h_z]
    P = [None] * n_levels
    H = [None] * n_levels
    P[-1], H[-1] = P_f, cols
    for level_i in range(n_levels - 1, 0, -1):
        scale = 1.0 / (1.0 + P[level_i] * sigma2[level_i])
        to_parent = groups.parent_matrix(level_i)
        P[level_i - 1] = to_parent @ (P[level_i] * scale)
        H[level_i - 1] = [to_parent @ (h * scale) for h in H[level_i]]
    c = [1.0 / (P[i] + 1.0 / sigma2[i]) for i in range(n_levels)]
    K = [c[i] / sigma2[i] for i in range(n_levels)]
    A = [[h * c[i] for h in H[i]] for i in range(n_levels)]
    #   BLUP of each column at the finest nodes
    m = list(A[0])
    for level_i in range(1, n_levels):
        parent = groups.parent[level_i]
        m = [K[level_i] * m_j[parent] + a_j for m_j, a_j in zip(m, A[level_i])]
    beta = _beta_gls_solve(XWX, XWz, G_x, np.column_stack(m), rng)
    a = []
    for A_l in A:
        a_l = A_l[p].copy()
        for j in range(p):
            a_l -= beta[j] * A_l[j]
        a.append(a_l)
    return beta, _draw_v_downward(groups, K, a, c, rng)


def _level_variance_draw(
    groups: NestedGroups,
    v: list[np.ndarray],
    sigma2: np.ndarray,
    rng: np.random.Generator,
    floor: float,
) -> np.ndarray:
    """Each level's variance | intercepts: scaled inverse chi-square, with a
    uniform prior on its sd (unchanged where fewer than 2 groups have data)."""
    sigma2 = sigma2.copy()
    for level_i in range(groups.n_levels):
        u = (
            v[level_i]
            if level_i == 0
            else (v[level_i] - v[level_i - 1][groups.parent[level_i]])
        )
        u = u[groups.has_data[level_i]]
        df = len(u) - 1
        if df >= 1:
            sigma2[level_i] = max(np.sum(u**2) / rng.chisquare(df), floor)
    return sigma2


def draw_random_intercepts(
    groups: NestedGroups,
    resid: np.ndarray,
    weight: np.ndarray,
    fit: RandomInterceptFit,
    rng: np.random.Generator,
    draw_variances: bool,
    fixed_sigma2_e: bool,
    variance_ratio_k: float | None = None,
    n_sweeps: int = 50,
) -> tuple[list[np.ndarray], np.ndarray, float]:
    """
    Draw every node's cumulative intercept v_l from its posterior.

    draw_variances=False: given fit's variance components (when the
    bootstrap already supplies parameter uncertainty).
    draw_variances=True: also integrating over the variance components -
    n_sweeps of blocked Gibbs started at the EM estimate (variances |
    intercepts are scaled inverse chi-square, with a uniform prior on each
    standard deviation, then redrawn non-centered - _interweave_scales - so
    an estimate at or near 0 can't hold the chain there; intercepts |
    variances is the exact joint draw).

    Returns (v per level, the sigma2 used for the final draw, sigma2_e used).
    """
    resid = np.asarray(resid, dtype=float)
    weight = np.asarray(weight, dtype=float)
    sigma2 = fit.sigma2.copy()
    s2e = fit.sigma2_e
    floor = 1e-10 * max(fit.sigma2_e, float(np.max(fit.sigma2)), 1e-12)

    if draw_variances:
        n_rows = len(resid)
        last = groups.codes_model[-1]
        for _ in range(n_sweeps):
            v = _draw_v(groups, resid, weight / s2e, sigma2, rng)
            if not fixed_sigma2_e:
                ss = np.sum(weight * (resid - v[-1][last]) ** 2)
                s2e = max(ss / rng.chisquare(max(n_rows - 1, 1)), floor)
            if variance_ratio_k is not None:
                sigma2 = np.full(groups.n_levels, s2e / variance_ratio_k)
                continue
            sigma2 = _level_variance_draw(groups, v, sigma2, rng, floor)
            #   ...and again non-centered, so a variance at or near 0 (e.g.
            #       an ML estimate on the boundary) can't hold the chain there
            _, sigma2 = _interweave_scales(groups, v, resid, weight / s2e, sigma2, rng)
            sigma2 = np.maximum(sigma2, floor)

    v = _draw_v(groups, resid, weight / s2e, sigma2, rng)
    return v, sigma2, s2e


class _PolyaGammaSampler:
    """
    PG(h, z) draws for a fixed set of shapes h, split over threads for many
    rows (polyagamma's samplers release the GIL), each thread with its own
    generator spawned from rng - so a seed still gives the same draws.
    """

    _MIN_ROWS_PER_THREAD = 25_000
    _MAX_THREADS = 8

    def __init__(self, h: np.ndarray, rng: np.random.Generator):
        from polyagamma import random_polyagamma

        self._random_polyagamma = random_polyagamma
        self.h = h
        n_threads = min(
            self._MAX_THREADS,
            Config().cpus or 1,
            max(len(h) // self._MIN_ROWS_PER_THREAD, 1),
        )
        self.chunks = np.array_split(np.arange(len(h)), n_threads)
        self.rngs = rng.spawn(n_threads)
        self.pool = ThreadPoolExecutor(n_threads) if n_threads > 1 else None

    def draw(self, z: np.ndarray) -> np.ndarray:
        if self.pool is None:
            return _draw_polyagamma(self.h, z, self.rngs[0], self._random_polyagamma)
        out = np.empty(len(z))

        def one(i):
            idx = self.chunks[i]
            out[idx] = _draw_polyagamma(
                self.h[idx], z[idx], self.rngs[i], self._random_polyagamma
            )

        list(self.pool.map(one, range(len(self.chunks))))
        return out

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


#   polyagamma's samplers reject a shape below about 1e-3
_PG_MIN_SHAPE = 1e-3
_PG_SERIES_TERMS = 200


def _draw_polyagamma(h, z, rng, random_polyagamma):
    """
    PG(h, z) draws. polyagamma's own samplers for h >= 1e-3; below that
    (e.g. a tiny bootstrap weight), the distribution's defining series
        PG(h, z) = 1 / (2 pi^2) sum_k g_k / ((k - 1/2)^2 + z^2 / (4 pi^2)),
        g_k ~ Gamma(h, 1),
    truncated at 200 terms plus the remainder's expectation. Rows with so
    little weight barely enter the likelihood, and the truncation error is
    a tiny fraction of an already tiny draw.
    """
    out = np.empty(len(h))
    small = h < _PG_MIN_SHAPE
    if (~small).any():
        out[~small] = random_polyagamma(h[~small], z[~small], random_state=rng)
    if small.any():
        h_s, c = h[small], (z[small] / (2 * np.pi)) ** 2
        k_half = (np.arange(1, _PG_SERIES_TERMS + 1) - 0.5) ** 2
        denom = k_half[None, :] + c[:, None]
        g = rng.gamma(h_s[:, None], size=denom.shape)
        #   Remainder (k > K): E[g_k] = h, and sum_{k>K} 1 / ((k-1/2)^2 + c)
        #       ~ 1 / (K + sqrt(c)) for large K - its expectation added
        tail = h_s / (_PG_SERIES_TERMS + np.sqrt(c))
        out[small] = ((g / denom).sum(axis=1) + tail) / (2 * np.pi**2)
    return out


@dataclass
class LogitMixedDraws:
    """
    logit_mixed_gibbs's result.

    beta : posterior mean of the fixed part
    fit : posterior means/variances of the intercepts (mean_v/var_v), and
        the posterior mean of each level's variance (sigma2); sigma2_e is 1
    v_draw / sigma2_draw / beta_draw : the chain's last draw of every node's
        cumulative intercept, the level variances it was drawn with, and beta
    row_draws : rows x n_row_draws draws of x_i beta + intercept, if asked
    """

    beta: np.ndarray
    fit: RandomInterceptFit
    v_draw: list[np.ndarray]
    sigma2_draw: np.ndarray
    beta_draw: np.ndarray
    row_draws: np.ndarray | None = None


#   A logit's x beta this far from 0 (a chance of 1 in 10 trillion) is going to infinity
_SEPARATED = 30.0


def logit_with_offset(
    X: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    offset: np.ndarray,
    beta_start: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-10,
    penalty: float = 0.0,
) -> np.ndarray:
    """
    Weighted maximum likelihood logit with a fixed offset (Newton/IRLS,
    unpenalized, with one exception below): logit P(y_i = 1) = offset_i + x_i beta.
    offset may be rows x K (e.g. K posterior draws): the likelihood is then
    averaged over its columns - the same as stacking K copies of the data,
    each with weight / K, without building them.

    If the predictors separate the yeses from the noes, the estimates have no
    maximum and would grow forever. Then it's fit again with the small ridge
    penalty that Logit has without group_levels (scikit-learn's default, C=1).
    """
    X = np.asarray(X, dtype=float)
    #   (not on the constant)
    ridge = penalty * (np.ptp(X, axis=0) > 0)
    offset = np.asarray(offset, dtype=float)
    beta = (
        np.zeros(X.shape[1])
        if beta_start is None
        else np.asarray(beta_start, float).copy()
    )
    for _ in range(max_iter):
        xb = X @ beta
        if not penalty and np.max(np.abs(xb)) > _SEPARATED:
            return logit_with_offset(X, y, weight, offset, max_iter=max_iter, tol=tol, penalty=1.0)
        if offset.ndim == 2:
            p = 1.0 / (1.0 + np.exp(-(offset + xb[:, None])))
            resid = y - p.mean(axis=1)
            curv = (p * (1 - p)).mean(axis=1)
        else:
            p = 1.0 / (1.0 + np.exp(-(offset + xb)))
            resid = y - p
            curv = p * (1 - p)
        grad = X.T @ (weight * resid) - ridge * beta
        H = X.T @ (X * (weight * curv)[:, None]) + np.diag(ridge)
        step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def logit_offset_group_effects(
    groups: NestedGroups,
    X: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    rng: np.random.Generator,
    u_start: np.ndarray | None = None,
    variance_ratio_k: float | None = None,
    n_draws_mcem: int | None = None,
    gibbs=None,
) -> tuple[np.ndarray, LogitMixedDraws]:
    """
    Logit with nested random intercepts, the fixed part WEIGHTED and the
    intercepts unweighted:
      1. beta: weighted logit with the starting intercepts as an offset
         (u_start - each donor row's intercept, e.g. from the last SRMI
         iteration; 0 if None)
      2. the intercepts (and level variances): Polya-Gamma Gibbs,
         unweighted, with x beta as the offset and a free constant
      3. beta again - a Monte Carlo EM step: the weighted logit over
         n_draws_mcem posterior draws of the intercepts (stacked, each
         with weight / n_draws_mcem), not their posterior mean, which
         would attenuate beta (a logit isn't linear in the intercept)
      4. the intercepts again, with the updated x beta as the offset
    At unit weights the fixed point is the GLMM's maximum likelihood beta.
    A chain started from u_start needs a shorter burn-in. gibbs: the
    sampler, by default logit_mixed_gibbs.

    Returns (beta, the last chain's draws) - its constant (draws.beta[0])
    belongs with the intercepts.
    """
    gibbs = logit_mixed_gibbs if gibbs is None else gibbs
    n_rows = len(y)
    ones_w = np.ones(n_rows)
    ones_x = np.ones((n_rows, 1))
    offset0 = np.zeros(n_rows) if u_start is None else np.asarray(u_start, float)
    beta = logit_with_offset(X, y, weight, offset=offset0)
    warm = u_start is not None
    v_start = groups.finest_from_rows(offset0) if warm else None
    draws = gibbs(
        groups,
        ones_x,
        y,
        ones_w,
        rng,
        variance_ratio_k=variance_ratio_k,
        init_v_finest=v_start,
        offset=X @ beta,
        n_burn=gibbs_burn_in(warm),
        n_keep=GIBBS_KEEP,
        n_row_draws=GIBBS_MCEM_DRAWS if n_draws_mcem is None else n_draws_mcem,
    )
    beta = logit_with_offset(X, y, weight, offset=draws.row_draws, beta_start=beta)
    draws = gibbs(
        groups,
        ones_x,
        y,
        ones_w,
        rng,
        variance_ratio_k=variance_ratio_k,
        init_v_finest=groups.finest(draws.v_draw),
        init_sigma2=draws.sigma2_draw,
        offset=X @ beta,
        #   Continues the chain above, after the small change in beta
        n_burn=10,
        n_keep=GIBBS_KEEP,
    )
    return beta, draws


def logit_mixed_gibbs(
    groups: NestedGroups,
    X: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    rng: np.random.Generator,
    draw_variances: bool = True,
    variance_ratio_k: float | None = None,
    init_v_finest: np.ndarray | None = None,
    init_sigma2: np.ndarray | None = None,
    n_burn: int = 300,
    n_keep: int = 300,
    offset: np.ndarray | None = None,
    n_row_draws: int = 0,
) -> LogitMixedDraws:
    """
    Logit with nested random intercepts, by Gibbs sampling with Polya-Gamma
    data augmentation (Polson, Scott & Windle 2013) - exact, so unlike PQL
    it doesn't underestimate the group variances when the clusters are
    small (e.g. households):

        logit P(y_i = 1) = x_i beta + v_L[g_L(i)]   (v: as in the module
                                                     docstring)

    Given omega_i ~ PG(w_i, eta_i), the likelihood is Gaussian in eta:
    z_i = kappa_i / omega_i ~ N(eta_i, 1 / omega_i), kappa_i = w_i (y_i - 1/2),
    so each sweep is
      1. omega | eta (Polya-Gamma; w is the precision weight, so a survey
         or bootstrap weight enters as the PG shape, a pseudo-likelihood)
      2. beta | omega, variances, with the intercepts integrated out
         (Gaussian, the GLS of fit_linear_mixed) - better mixing than
         beta | intercepts, as the fixed intercept and the group intercepts
         trade off
      3. intercepts | beta, omega, variances (the exact tree draw)
      4. each level's variance | intercepts (scaled inverse chi-square,
         uniform prior on its sd - as draw_random_intercepts), then again
         in the non-centered parameterization (interweaving, see
         _interweave_scales) so it can't stick near 0; or held at sigma2_e / k with
         variance_ratio_k (sigma2_e is 1 here)

    draw_variances=False (the bootstrap supplies parameter uncertainty):
    the variances are sampled through the burn-in, then held at their
    burn-in posterior mean while the intercepts are kept. True: sampled
    throughout, so the last draw integrates over them.

    beta has a flat prior. X must include a constant column. weight is used
    as given (rescale it - e.g. to average 1 - before calling).
    init_v_finest (finest nodes' cumulative intercepts) and init_sigma2
    (level variances), e.g. from an earlier SRMI iteration, start the chain;
    otherwise it starts at 0 and 1. offset: a fixed part of each row's
    linear predictor, added to x_i beta (e.g. another model's logit score).
    n_row_draws: also keep that many draws (evenly spaced over the kept
    sweeps) of each row's x_i beta + intercept - row_draws, rows x draws -
    e.g. for a Monte Carlo EM step on a fixed part outside the chain.

    Needs the optional polyagamma package (survey-kit[polyagamma]).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    weight = np.asarray(weight, dtype=float)
    p = X.shape[1]
    n_levels = groups.n_levels
    last_codes = groups.codes_model[-1]
    x_constant = p == 1 and bool(np.all(X[:, 0] == 1.0))
    to_finest = None if x_constant else groups.finest_matrix()
    kappa = weight * (y - 0.5)
    positive = weight > 0
    offset = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float)

    if variance_ratio_k is not None:
        sigma2 = np.full(n_levels, 1.0 / variance_ratio_k)
    elif init_sigma2 is not None:
        sigma2 = np.asarray(init_sigma2, dtype=float).copy()
    else:
        sigma2 = np.full(n_levels, 1.0)
    v_finest = (
        np.zeros(groups.n_nodes[-1])
        if init_v_finest is None
        else np.asarray(init_v_finest)
    )
    beta = np.zeros(p)
    sum_v = [np.zeros(groups.n_nodes[i]) for i in range(n_levels)]
    sum_v2 = [np.zeros(groups.n_nodes[i]) for i in range(n_levels)]
    sum_beta = np.zeros(p)
    sum_sigma2 = np.zeros(n_levels)
    burn_sigma2 = np.zeros(n_levels)
    keep_at = (
        set(n_burn + np.linspace(0, n_keep - 1, n_row_draws).round().astype(int))
        if n_row_draws > 0
        else set()
    )
    row_draws = []
    v = None
    #   A zero-weight row (e.g. left out of a bootstrap resample) has no
    #       likelihood: omega 0, so it adds nothing below
    all_positive = bool(positive.all())
    pg = _PolyaGammaSampler(weight if all_positive else weight[positive], rng)
    xb = np.zeros(len(y))
    #   The sweep's matrix products are small: BLAS's own threads, idling
    #       hot between them, would only slow the threaded PG draws
    blas_limit = threadpool_limits(limits=1, user_api="blas")
    try:
        for sweep in range(n_burn + n_keep):
            if x_constant:
                #   One gather: the constant added at the group level
                eta = offset + (v_finest + beta[0])[last_codes]
            else:
                eta = offset + xb + v_finest[last_codes]
            if all_positive:
                omega = np.maximum(pg.draw(eta), 1e-12)
                z = kappa / omega - offset
            else:
                omega = np.zeros(len(y))
                omega[positive] = np.maximum(pg.draw(eta[positive]), 1e-12)
                z = (
                    np.divide(kappa, omega, out=np.zeros(len(y)), where=positive)
                    - offset
                )

            #   Everything below needs the rows only through sums over each
            #       finest group (and X'WX, X'Wz)
            P_f, h_z = _finest_sums(groups, omega, z)
            if x_constant:
                #   X a column of ones: W X's sums are P_f
                G_x = P_f[:, None]
                XWX = np.array([[P_f.sum()]])
                XWz = np.array([h_z.sum()])
            else:
                WX = X * omega[:, None]
                G_x = np.asarray(to_finest @ WX)
                XWX = X.T @ WX
                XWz = WX.T @ z

            #   beta | omega, variances - intercepts integrated out
            #   then intercepts | beta, omega, variances
            beta, v = _draw_beta_and_v(groups, XWX, XWz, G_x, P_f, h_z, sigma2, rng)
            if x_constant:
                h_f = h_z - P_f * beta[0]
            else:
                xb = X @ beta
                h_f = h_z - G_x @ beta
            v_finest = v[-1]

            #   variances | intercepts
            if variance_ratio_k is None and (draw_variances or sweep < n_burn):
                sigma2 = _level_variance_draw(groups, v, sigma2, rng, 1e-10)
                v, sigma2 = _interweave_scales_from(groups, v, P_f, h_f, sigma2, rng)
                v_finest = v[-1]
                if sweep >= n_burn // 2 and sweep < n_burn:
                    burn_sigma2 += sigma2
                if not draw_variances and sweep == n_burn - 1:
                    sigma2 = burn_sigma2 / (n_burn - n_burn // 2)

            if sweep in keep_at:
                if x_constant:
                    row_draws.append((v_finest + beta[0])[last_codes])
                else:
                    row_draws.append(X @ beta + v_finest[last_codes])
            if sweep >= n_burn:
                for level_i in range(n_levels):
                    sum_v[level_i] += v[level_i]
                    sum_v2[level_i] += v[level_i] ** 2
                sum_beta += beta
                sum_sigma2 += sigma2
    finally:
        pg.close()
        blas_limit.restore_original_limits()

    mean_v = [s / n_keep for s in sum_v]
    var_v = [np.maximum(s2 / n_keep - m**2, 0.0) for s2, m in zip(sum_v2, mean_v)]
    fit = RandomInterceptFit(
        sigma2=sum_sigma2 / n_keep,
        sigma2_e=1.0,
        mean_v=mean_v,
        var_v=var_v,
        n_iter=n_burn + n_keep,
        converged=True,
    )
    return LogitMixedDraws(
        beta=sum_beta / n_keep,
        fit=fit,
        v_draw=v,
        sigma2_draw=sigma2.copy(),
        beta_draw=beta.copy(),
        row_draws=np.column_stack(row_draws) if row_draws else None,
    )


def intercepts_by_group(
    groups: NestedGroups, values_finest: np.ndarray, name: str
) -> pl.DataFrame:
    """One row per finest-level group combination, with its value in name."""
    return groups.df_finest_keys.with_columns(
        pl.Series(name, np.asarray(values_finest, dtype=float))
    )
