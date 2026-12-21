"""
SRMI chain convergence diagnostics - matches mice's convergence()
function (amices/mice R/convergence.R) as closely as possible, down to
the exact algorithm mice itself delegates to for the potential scale
reduction factor: rstan::Rhat(), i.e. the rank-normalized, folded,
split-Rhat of Vehtari, Gelman, Simpson, Carpenter & Burkner (2021),
"Rank-Normalization, Folding, and Localization: An Improved R-hat for
Assessing Convergence of MCMC" (Bayesian Analysis). Verified against the
actual R source (stan-dev/posterior's R/convergence.R and
R/split_chains.R, and amices/mice's R/convergence.R) rather than
documentation summaries.

Every function here operates on a plain (n_iterations, n_chains) numpy
array - "chains" are SRMI implicates, "draws" are chainMean/chainStd (the
mean/std of a variable's own newly-imputed values each iteration, not
the whole column) rather than posterior samples, but the diagnostic math
is identical.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import rankdata, norm


def split_chains(x: np.ndarray) -> np.ndarray:
    """
    Split each chain (column) into two halves, doubling the number of
    chains - drops the middle row if n_iterations is odd. Matches
    posterior's .split_chains() exactly (including which half a middle
    row is excluded from).
    """
    niter = x.shape[0]
    if niter == 1:
        return x.copy()
    half = niter / 2.0
    first = x[: int(np.floor(half))]
    second = x[int(np.ceil(half + 1)) - 1 :]
    return np.concatenate([first, second], axis=1)


def z_scale(x: np.ndarray) -> np.ndarray:
    """
    Rank-normalize: replace every value (across the WHOLE array, not
    per-chain - matches R's rank() on a matrix, which flattens) by its
    rank (average rank for ties), then apply Blom's (1958) fractional-
    offset (c=3/8) inverse-normal-CDF transform. NaN values keep their
    position (as NaN) and don't participate in the ranking.
    """
    flat = x.ravel()
    valid = ~np.isnan(flat)
    out = np.full_like(flat, np.nan, dtype=float)
    if valid.sum() > 0:
        r = rankdata(flat[valid], method="average")
        c = 3.0 / 8.0
        s = valid.sum()
        u = (r - c) / (s - 2 * c + 1)
        out[valid] = norm.ppf(u)
    return out.reshape(x.shape)


def fold_draws(x: np.ndarray) -> np.ndarray:
    """Fold around the grand median (all chains combined) - |x - median(x)|."""
    return np.abs(x - np.nanmedian(x))


def _rhat_basic(x: np.ndarray) -> float:
    """
    Classic Gelman-Rubin Rhat on already-transformed (split, rank-
    normalized) draws. NaN if there's not enough data (fewer than 2
    chains or 2 iterations) or within-chain variance is exactly 0.
    """
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return float("nan")
    if np.any(np.isnan(x)) or np.any(np.isinf(x)):
        return float("nan")
    niterations, nchains = x.shape
    chain_mean = x.mean(axis=0)
    chain_var = x.var(axis=0, ddof=1)
    var_between = niterations * chain_mean.var(ddof=1)
    var_within = chain_var.mean()
    if var_within == 0:
        return float("nan")
    return float(np.sqrt((var_between / var_within + niterations - 1) / niterations))


def rhat(x: np.ndarray) -> float:
    """
    Rhat = max(bulk-Rhat, tail-Rhat) - the improved R-hat of Vehtari et
    al. (2021), matching posterior::rhat()/rstan::Rhat() exactly. x is
    (n_iterations, n_chains) of raw chain-mean or chain-sd values for
    ONE variable. NaN propagates (matches R's max(NA, x) == NA - no
    na.rm) if either half is undefined.
    """
    rhat_bulk = _rhat_basic(z_scale(split_chains(x)))
    rhat_tail = _rhat_basic(z_scale(split_chains(fold_draws(x))))
    if np.isnan(rhat_bulk) or np.isnan(rhat_tail):
        return float("nan")
    return max(rhat_bulk, rhat_tail)


def drift(x: np.ndarray) -> float:
    """
    The chains' shared trend over x's iterations, in units of the spread
    between chains: the chains' average least-squares slope times the
    window (the change over it), over the between-chain sd (averaged over
    the iterations). Chains moving in parallel - which R-hat can't see,
    since they agree with each other - give a large value; noise, or
    chains trending in opposite directions, a small one. Signed. For pure
    noise its sd is about (n - 1) / sqrt(m n (n^2 - 1) / 12) for n
    iterations of m chains: 0.57 for 5 of 5, 0.89 for 5 of 2. NaN with
    fewer than 3 iterations or 2 chains, or any NaN in x.
    """
    n, m = x.shape
    if n < 3 or m < 2 or np.isnan(x).any():
        return float("nan")
    t = np.arange(n) - (n - 1) / 2
    slopes = t @ (x - x.mean(axis=0)) / (t @ t)
    sd_between = x.std(axis=1, ddof=1).mean()
    if sd_between == 0:
        return float("nan")
    return float(slopes.mean() * (n - 1) / sd_between)


def autocorrelation_mice(param: np.ndarray) -> np.ndarray:
    """
    mice's own "ac" diagnostic - NOT the FFT-based within-chain
    autocorrelation posterior::ess_bulk() etc. use. At each iteration t
    (1-indexed), the CUMULATIVE MEAN of lag-1 Pearson correlations
    computed ACROSS CHAINS between consecutive iterations' chain-mean
    (or chain-sd) vectors - i.e. cor(param[t-2, :], param[t-1, :]) for
    each t from 2 to T, averaged (running) up through t. Undefined
    correlations (fewer than 2 pairwise-complete chains, or a constant
    vector) are treated as 0 before averaging, matching mice's
    coalesce(cor(...), 0). Index 0 (iteration 1) is always NaN - no
    lag-1 correlation is defined yet.

    param : (n_iterations, n_chains)
    Returns an (n_iterations,) array.
    """
    t = param.shape[0]
    ac = np.full(t, np.nan)
    if t < 2:
        return ac

    raw = np.zeros(t - 1)
    for itr in range(1, t):
        a = param[itr - 1, :]
        b = param[itr, :]
        mask = ~np.isnan(a) & ~np.isnan(b)
        corr = np.nan
        if mask.sum() >= 2:
            a_m, b_m = a[mask], b[mask]
            if a_m.std() > 0 and b_m.std() > 0:
                corr = float(np.corrcoef(a_m, b_m)[0, 1])
        raw[itr - 1] = 0.0 if np.isnan(corr) else corr

    ac[1:] = np.cumsum(raw) / np.arange(1, t)
    return ac


def convergence_table(
    chain_mean: dict[str, np.ndarray],
    chain_std: dict[str, np.ndarray],
    diagnostic: str = "all",
    parameter: str = "mean",
) -> pl.DataFrame:
    """
    Assemble the final long-format diagnostics table, one row per
    (iteration, variable) - same shape/column names as mice's own
    convergence(): ".it", "vrb", and "ac" and/or "psrf", plus "drift"
    (not in mice): drift() over the second half of the iterations so
    far, the window SRMI's convergence check uses.

    Parameters
    ----------
    chain_mean, chain_std : dict[str, np.ndarray]
        {variable: (n_iterations, n_chains) array}, already assembled
        (e.g. from each SRMI implicate's own Impute.chain_mean/
        chain_std accumulation) - values may be NaN/None-derived NaN
        for a variable/iteration/chain that has nothing to report
        (e.g. a non-numeric target, or nothing to impute that round).
    diagnostic : str
        "all", "ac", "psrf", "gr" (alias for "psrf"), or "drift".
    parameter : str
        "mean" or "sd" - which of chain_mean/chain_std to diagnose.

    Returns
    -------
    pl.DataFrame
        Columns: ".it", "vrb", plus "ac", "psrf" and/or "drift" per
        `diagnostic`.
    """
    if diagnostic not in ("all", "ac", "psrf", "gr", "drift"):
        raise ValueError(
            f"diagnostic={diagnostic!r} not recognized - use 'all', 'ac', "
            f"'psrf', 'gr', or 'drift'"
        )
    if parameter not in ("mean", "sd"):
        raise ValueError(f"parameter={parameter!r} not recognized - use 'mean' or 'sd'")

    source = chain_mean if parameter == "mean" else chain_std
    want_ac = diagnostic in ("all", "ac")
    want_psrf = diagnostic in ("all", "psrf", "gr")
    want_drift = diagnostic in ("all", "drift")

    rows = []
    for vrb, param in source.items():
        t = param.shape[0]
        ac_vals = autocorrelation_mice(param) if want_ac else None
        for itr in range(1, t + 1):
            rowi = {".it": itr, "vrb": vrb}
            if ac_vals is not None:
                rowi["ac"] = ac_vals[itr - 1]
            if want_psrf:
                rowi["psrf"] = rhat(param[:itr, :])
            if want_drift:
                rowi["drift"] = drift(param[itr // 2 : itr, :])
            rows.append(rowi)

    if not rows:
        cols = {".it": [], "vrb": []}
        if want_ac:
            cols["ac"] = []
        if want_psrf:
            cols["psrf"] = []
        if want_drift:
            cols["drift"] = []
        return pl.DataFrame(cols)

    return pl.DataFrame(rows)


def convergence_long_table(
    chain_mean: dict[str, np.ndarray],
    chain_std: dict[str, np.ndarray],
) -> pl.DataFrame:
    """
    Long/tidy-format chain trace data for plotting - the same
    chainMean/chainVar mice's own plot.mids() reads, reshaped fully
    long (one row per iteration x implicate x variable x parameter)
    rather than mice's wide-columns-plus-lattice-facets shape, which is
    what a tidy plotting library (e.g. plotly express) wants directly.

    Parameters
    ----------
    chain_mean, chain_std : dict[str, np.ndarray]
        {variable: (n_iterations, n_chains) array} - same shape
        convergence_table() takes.

    Returns
    -------
    pl.DataFrame
        Columns: ".it" (1-indexed iteration), "implicate" (1-indexed),
        "vrb" (variable name), "parameter" ("mean" or "sd"), "value".
    """
    rows = []
    for parameter, source in (("mean", chain_mean), ("sd", chain_std)):
        for vrb, param in source.items():
            t, m = param.shape
            for itr in range(1, t + 1):
                for chain in range(1, m + 1):
                    rows.append(
                        {
                            ".it": itr,
                            "implicate": chain,
                            "vrb": vrb,
                            "parameter": parameter,
                            "value": param[itr - 1, chain - 1],
                        }
                    )

    if not rows:
        return pl.DataFrame(
            {".it": [], "implicate": [], "vrb": [], "parameter": [], "value": []}
        )

    return pl.DataFrame(rows)


#   Calibrated R-hat limits for SRMI.Convergence(rhat_limit="calibrated").
#
#   With SRMI's short chains (a handful of implicates, tens of iterations)
#       R-hat is noisy: even perfectly mixed chains exceed the usual 1.1
#       (or 1.01) cutoffs often - those assume hundreds of draws. So the
#       limit is instead the value perfectly mixed chains would only exceed
#       with small probability, for this many chains and draws.
#
#   Exact by simulation: rank-normalized R-hat only sees ranks, and for
#       exchangeable continuous draws every arrangement of ranks is equally
#       likely, so its distribution for perfectly mixed chains depends only
#       on (draws, chains) - not on the variable's distribution - and iid
#       normal draws give it exactly.
_rhat_limit_cache: dict = {}


def _rhat_basic_vectorized(x: np.ndarray) -> np.ndarray:
    """_rhat_basic for a stack of (n_iterations, n_chains) arrays, (S, n, m)."""
    n = x.shape[1]
    chain_mean = x.mean(axis=1)
    var_within = x.var(axis=1, ddof=1).mean(axis=1)
    var_between = n * chain_mean.var(axis=1, ddof=1)
    return np.sqrt((var_between / var_within + n - 1) / n)


def _z_scale_vectorized(x: np.ndarray) -> np.ndarray:
    """z_scale applied to each (n, m) array in a (S, n, m) stack."""
    s, n, m = x.shape
    r = rankdata(x.reshape(s, n * m), method="average", axis=1)
    c = 3.0 / 8.0
    return norm.ppf((r - c) / (n * m - 2 * c + 1)).reshape(s, n, m)


def _split_chains_vectorized(x: np.ndarray) -> np.ndarray:
    """split_chains applied to each (n, m) array in a (S, n, m) stack."""
    half = x.shape[1] / 2.0
    first = x[:, : int(np.floor(half))]
    second = x[:, int(np.ceil(half + 1)) - 1 :]
    return np.concatenate([first, second], axis=2)


def rhat_null_draws(
    n_draws: int, n_chains: int, n_sims: int, rng: np.random.Generator
) -> np.ndarray:
    """
    n_sims draws of rhat() for perfectly mixed chains (iid draws) of
    n_draws draws each, n_chains chains.
    """
    x = rng.standard_normal((n_sims, n_draws, n_chains))
    bulk = _rhat_basic_vectorized(_z_scale_vectorized(_split_chains_vectorized(x)))
    folded = np.abs(x - np.median(x.reshape(n_sims, -1), axis=1)[:, None, None])
    tail = _rhat_basic_vectorized(
        _z_scale_vectorized(_split_chains_vectorized(folded))
    )
    return np.maximum(bulk, tail)


def calibrated_rhat_limit(
    n_draws: int,
    n_chains: int,
    n_tests: int,
    alpha: float,
    rng: np.random.Generator,
) -> float:
    """
    The R-hat limit perfectly mixed chains stay under, for every one of
    n_tests statistics at once, with probability 1 - alpha (Sidak: each
    statistic's limit is its 1 - (1 - (1 - alpha)^(1/n_tests)) quantile).
    The statistics checked (means and sds of related variables) aren't
    independent, which makes this conservative - easier to pass - not
    stricter. Cached by (n_draws, n_chains, n_tests, alpha).
    """
    key = (int(n_draws), int(n_chains), int(n_tests), float(alpha))
    if key not in _rhat_limit_cache:
        tail_prob = 1 - (1 - alpha) ** (1 / max(n_tests, 1))
        #   Enough simulations to put ~100 in the tail
        n_sims = int(min(max(100 / tail_prob, 20_000), 400_000))
        chunk = 20_000
        draws = np.concatenate(
            [
                rhat_null_draws(n_draws, n_chains, min(chunk, n_sims - start), rng)
                for start in range(0, n_sims, chunk)
            ]
        )
        _rhat_limit_cache[key] = float(np.quantile(draws, 1 - tail_prob))
    return _rhat_limit_cache[key]
