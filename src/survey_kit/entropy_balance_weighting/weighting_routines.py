from __future__ import annotations

from timeit import default_timer as timer
from typing import TYPE_CHECKING, NamedTuple, cast

import numexpr as ne
import numpy as np
import scipy
import scipy.sparse as sp

from .. import logger
from . import linalg_compat, shared
from .shared import sp_fmt_flag, sparse_array

if TYPE_CHECKING:
    from .typing import Any, AnyArray, FArr, Optional, SparseArr


DEFAULT_OPTIMALITY_CRITERION = 1e-10
DEFAULT_ELASTIC_ETA = 40.0
FRACTION_TO_BOUNDARY = 0.995
DUALITY_GAP_TOLERANCE = 1e-6
ETA_GROWTH_FACTOR = 10.0
MAX_ELASTIC_ETA = 7.5e6
SATURATED_SLACK_MULTIPLIER = 0.01
VIOLATION_SHRINK_FACTOR = 0.9
NON_FINITE_WEIGHTS_MESSAGE = "New weights are not finite."
KNOWN_OPTIONS = frozenset(
    {
        "max_steps",
        "bounds",
        "initial_ratio_guess",
        "optimality_criterion",
        "save_problem_data",
        "save_failure_data",
        "step_tol",
        "eta",
    }
)


def weight(
    *,
    method: str = "eb",
    mean_population_moments: FArr,
    x_sample: AnyArray,
    weights0: FArr,
    options: Optional[dict[Any, Any]] = None,
) -> shared.WeightingResults:
    """
    Weight a sample to target moments.

    Solves the problem of reweighting existing data to
    match moments taken from outside of the data set. The
    changes to the weights are the lowest-distance adjustment
    that can match the new moments.

    The arguments should be scaled so that
    np.mean(weights0[:, None] * x_sample, axis=0)
    would ideally equal mean_population_moments.

    Implementation of minimizing the entropy divergence
    currently follows a mixed dual/primal-dual approach described
    in Sanders (2024) "Accelerating Entropy Balance Reweighting".
    Implementation details may change, so future results may not be
    numerically identical to current, nor is future convergence guaranteed.

    Generalized REGression (GREG) is also supported by passing `method="greg"`.
    Resulting weights may be negative.

    Some features that are of use can be accessed by passing in the
    "options" dictionary: for example, explicit bounds on the ratios
    of new to old weights, setting the initial guess,
    and convergence criterion.

    Parameters
    ----------
    method: str
        Criterion function: "eb" for Entropy Balance,
        "greg" for Generalized REGression.

    mean_population_moments : FArr
        The target population moments.

    x_sample : scipy.SparseArray | numpy.NDArray
        The #obs x #moments observation-level data.
        Can be either a scipy sparse array (csc_array/csr_array)
        or dense numpy array. Speed/memory tradeoffs will apply
        depending on the structure of the matrix.

    weights0 : FArr
        The initial weights.

    options : Optional[dict[str, Any]], optional.
        An optional dictionary of algorithm options to be set, by default None

        max_steps : int, default 100.
            Maximum number of iterations to perform.

        bounds : tuple[float, float], default None.
            Lower and upper ratio bounds.
            Must contain initial guess (or lb<1.0<ub if initial guess not set).
            With this option not null, the returned weights may only give
            an approximate moments match, and failure to match exactly
            means the initial problem is infeasible. See the paper for details.

        initial_ratio_guess : FArr, default np.ones(n).
            Initial values of weight ratios to guess.
            Included to allow for "warm starts" from previous runs,
            otherwise typically slows convergence.

        optimality_criterion : float, default 1e-10.
            Acceptable deviation of optimality error from 0.

        save_problem_data: str | None, default None.
            If non-null, write the moments, X, and weights0 to a zip file at this
            location for later use.

        save_failure_data: str | None, default None.
            If non-null and convergence fails,
            write the moments, X, and weights0 to a zip file at this location for
            later use.

        step_tol : float, default 1e-8.
            Step sizes that are considered zero.

        eta : float, default 40.
            Penalty parameter used in elastic mode. Not intended for
            significant use. If the problem is infeasible this governs
            the tradeoff between satisfying constraints and minimizing the
            criterion. (If the problem is feasible, has no effect.)

    Returns
    -------
    shared.WeightingResults
        An object holding the results. The most useful attributes it has are
        "new_weights", a FArr of the new weights, and "converged", a boolean
        that is True if successfully converged and False otherwise.

    Examples
    --------
    Generate some Xs and a set of external moments:
    >>> from survey_kit.entropy_balance_weighting import weighting_routines as aw
    >>> import numpy as np

    >>> np.random.seed(1252)
    >>> n = 10000
    >>> k = 3
    >>> x = np.random.uniform(size=(n, k))

    >>> weights0 = np.ones(n)
    >>> mean_population_moments = np.mean(np.random.uniform(size=(300, k)), 0)

    Observe the aggregates of the sampled X's miss the moments:
    >>> np.dot(x.T, weights0) - mean_population_moments * np.sum(weights0)
    array([ 93.81757113, -24.70450999, -95.58057256])

    Run the EBW procedure, returning an object containing the results:
    >>> res = aw.weight(method="eb",
    ...         mean_population_moments=mean_population_moments,
    ...         x_sample=x, weights0=weights0
    ... )

    Check the new weights "look" close to the original weights:
    >>> res.new_weights
    array([1.02006127, 0.99276564, 1.00425154, ..., 1.08270518, 0.92989575,
        1.05630744], shape=(10000,))

    Verify the weighted totals now match the moments:
    >>> np.dot(x.T, res.new_weights) - mean_population_moments * np.sum(weights0)
    array([ 1.09139364e-11, -1.36424205e-11, -9.09494702e-13])

    Run the EBW procedure explicitly enforcing bounds on the new ratios:
    >>> res = aw.weight(method="eb",
    ...         mean_population_moments=mean_population_moments,
    ...         x_sample=x, weights0=weights0,
    ...         options={"bounds": (0.95, 1.05)}
    ... )
    >>> res.new_weights
    array([1.05, 0.95, 1.05, ..., 1.05, 0.95, 1.05], shape=(10000,))

    Under these bounds, can't satisfy all three moment conditions simultaneously.
    Satisfy as many constraints as possible, and still fit better than initial weights:
    >>> res.constraint_violations
    array([ 2.39854377e+01,  6.66659616e-10, -5.26597432e-10])

    """
    start_time = timer()

    x_sample = shared.as_float64(x_sample)
    weights0 = np.asarray(weights0, dtype=np.float64)
    mean_population_moments = np.asarray(mean_population_moments, dtype=np.float64)
    if shared.inputs_are_invalid(x_sample, weights0, mean_population_moments):
        raise ValueError(
            "Inputs include invalid values (NaNs, non-positive weights, etc)"
        )

    if method not in ("eb", "greg"):
        raise NotImplementedError("Only EB and GREG currently supported.")

    if not options:
        options = {}

    raise_on_unknown_options(options)
    if options.get("bounds"):
        return weighting_elastic_with_penalty_growth(
            method=method,
            mean_population_moments=mean_population_moments,
            x_sample=x_sample,
            weights0=weights0,
            options=options,
        )

    logger.info("\nAccelerated Weighting, Sanders (2024)")
    logger.info(f"Input matrix is sparse? {sp.issparse(x_sample)}")
    n, k = x_sample.shape
    logger.info(f"Problem Size: {n} rows, {k} moments")
    logging_header()

    q: FArr = weights0 / np.sum(weights0)

    if sp.issparse(x_sample):
        x_sample = sparse_array(x_sample)

    multipliers = np.zeros(k)
    m = mean_population_moments
    continue_weighting = True
    n_steps = 0

    failure_state = True
    dual_step = np.full_like(multipliers, np.inf)

    status: dict[str, Any] = {
        "n_steps": -1,
        "f_val": 0.0,
        "norm_Ce": np.array(np.inf),
        "norm_Cd": np.array(np.inf),
        "primal_step_size": np.inf,
        "dual_step_size": np.inf,
        "optimality_violation": np.inf,
        "backtrack": 1.0,
    }

    def _jac(x: FArr) -> FArr:
        out: FArr = np.log(x / q) if method == "eb" else x / q - 1
        return out

    weight_change = np.full(n, np.inf)
    backtrack = 1.0
    wstar = np.copy(options.get("initial_ratio_guess", np.ones(n))) * q
    dot = linalg_compat.dot_product_mkl
    optimality_criterion = options.get(
        "optimality_criterion", DEFAULT_OPTIMALITY_CRITERION
    )
    error_message = ""
    moment_scale = compute_moment_scale(x_sample, q)
    symmetric_solver = linalg_compat.make_symmetric_solver()

    if method == "greg":
        greg_hess = compute_weighted_gram_for_solver(x_sample, q, dot)

    while continue_weighting:
        f_val = (
            ne.evaluate("sum(wstar * log(wstar / q) - wstar + q)")
            if method == "eb"
            else 1 / 2 * ne.evaluate("sum(q * (wstar / q - 1)**2)")
        )
        Ce = np.sum(weights0) * (dot(x_sample.T, wstar) - m)
        Cd = _jac(wstar) - dot(x_sample, multipliers)
        optimality_violation = shared.full_problem_violation(
            Cd, Ce / np.sum(weights0) / moment_scale
        )

        status = {
            "n_steps": status["n_steps"] + 1,
            "f_val": f_val,
            "norm_Ce": np.linalg.norm(Ce),
            "norm_Cd": np.linalg.norm(Cd),
            "primal_step_size": np.linalg.norm(weight_change / q),
            "dual_step_size": np.linalg.norm(dual_step),
            "optimality_violation": optimality_violation,
            "backtrack": backtrack,
        }
        log_status(status)

        if optimality_violation < optimality_criterion:
            logger.info("Optimality converged.")
            failure_state = False
            break
        if n_steps >= (max_steps := options.get("max_steps", 100)):
            failure_state = True
            error_message = f"Max steps {max_steps} exceeded."
            logger.info(error_message)
            break

        def calc_hessian(wstar: FArr) -> AnyArray:
            if method == "eb":
                return compute_weighted_gram_for_solver(x_sample, wstar, dot)
            return greg_hess

        hess = calc_hessian(wstar)
        hessian_diagonal = floor_hessian_diagonal(hess.diagonal())

        def compute_regularization_term(
            Cd: FArr, Ce: FArr, wstar: FArr, hessian_diagonal: FArr
        ) -> float:
            """
            Compute the term to deal with collinearity.

            Opus 5.5 did testing of various approaches and recommended this one.
            """
            hessian_weights = wstar if method == "eb" else q
            nu_k = np.sqrt(
                np.sum(hessian_weights * Cd**2)
                + np.sum((Ce / np.sum(weights0)) ** 2 / hessian_diagonal)
            )
            theta = 1e-6
            delta = 1.0
            return float(max(1e-12, theta * nu_k**delta))

        dual_step_penalty = compute_regularization_term(Cd, Ce, wstar, hessian_diagonal)

        rhs_bmat = wstar * Cd if method == "eb" else q * Cd
        rhs_dual_step = -(Ce / np.sum(weights0) - dot(x_sample.T, rhs_bmat))

        if sp.issparse(hess):
            dual_step, dual_step_penalty = symmetric_solver.solve(
                hess, hessian_diagonal, dual_step_penalty, rhs_dual_step
            )
        else:
            while True:
                try:
                    dual_step = scipy.linalg.solve(
                        hess + dual_step_penalty * sp.diags_array(hessian_diagonal),
                        rhs_dual_step,
                        assume_a="pos",
                    )
                    break
                except np.linalg.LinAlgError:
                    dual_step_penalty *= 10
                    continue
        primal_step_scaler = wstar if method == "eb" else q
        primal_step = (
            -Cd + dot(x_sample, np.atleast_1d(dual_step))
        ) * primal_step_scaler
        if method == "eb":
            backtrack = shared.calculate_feasible_step_lengths(
                wstar, primal_step, tau=0.995
            )
        primal_new_w = wstar + backtrack * primal_step
        x_times_lm = dot(x_sample, multipliers + dual_step)
        if method == "eb":
            dual_new_w = q * ne.evaluate("exp(x_times_lm)")
        else:
            dual_new_w = q * (1 + x_times_lm)

        Ce_primal = np.sum(weights0) * (dot(x_sample.T, primal_new_w) - m)
        Ce_dual = np.sum(weights0) * (dot(x_sample.T, dual_new_w) - m)

        if np.linalg.norm(Ce_dual) < np.linalg.norm(Ce_primal):
            new_w = dual_new_w
        else:
            new_w = primal_new_w

        primal_step_was_taken = new_w is primal_new_w
        if method == "eb" and (
            np.any(new_w == 0.0) or (primal_step_was_taken and backtrack < 0.01)
        ):
            error_message = "Bad step. Usually means feasibility in doubt."
            logger.info(error_message)
            logger.info(
                "Run weight with options={'bounds': (0.0, None)}"
                "\nwhich will return a certificate of infeasibility, along"
                "\nwith a best attempt at a solution."
            )
            failure_state = True
            break

        multipliers += dual_step
        weight_change = new_w - wstar
        wstar = new_w
        n_steps += 1

        if shared.step_sizes_converged(
            options.get("step_tol", 1e-8),
            weight_change / q,
            dot(x_sample.T, weight_change) / moment_scale,
        ):
            moment_violation = float(
                np.linalg.norm((dot(x_sample.T, wstar) - m) / moment_scale)
            )
            gap = duality_gap(method, wstar, dual_new_w, x_times_lm, q)
            gap_is_closed = gap <= DUALITY_GAP_TOLERANCE * max(1.0, float(f_val))
            if gap_is_closed or moment_violation >= optimality_criterion:
                failure_state, error_message = summarize_step_size_stop(
                    moment_violation, optimality_criterion
                )
                break
        elif np.any([np.isnan(np.linalg.norm(x)) for x in (f_val, Cd, Ce, wstar)]):
            error_message = "NaN in optimality conditions"
            logger.info(error_message)
            failure_state = True
            break
    symmetric_solver.release()
    with np.errstate(over="ignore"):
        final_weights = wstar * np.sum(weights0)
    failure_state, error_message = fail_on_non_finite_weights(
        failure_state, error_message, final_weights
    )
    logger.info(f"Time elapsed: {timer() - start_time}")
    logger.info(f"Optimization completed, success?: {not failure_state}")

    if dumpfile := options.get("save_problem_data"):
        shared.dump_problem_to_zip(
            dumpfile, mean_population_moments, x_sample, weights0
        )
    if (dumpfile := options.get("save_failure_data")) and failure_state:
        shared.dump_problem_to_zip(
            dumpfile, mean_population_moments, x_sample, weights0
        )

    new_weights = final_weights if not failure_state else weights0
    results = shared.WeightingResults(
        new_weights=new_weights,
        failure_weights=final_weights,
        equality_multipliers_estimate=multipliers,
        converged=not failure_state,
        n_iterations=n_steps,
        constraint_violations=np.sum(weights0) * (dot(x_sample.T, wstar) - m),
        error_message=error_message,
    )

    return results


def raise_on_unknown_options(options: dict[Any, Any]) -> None:
    """Reject misspelled or retired option names instead of ignoring them."""
    unknown_options = sorted(str(key) for key in set(options) - KNOWN_OPTIONS)
    if unknown_options:
        raise ValueError(f"Unknown options: {unknown_options}")


def fail_on_non_finite_weights(
    failure_state: bool, error_message: str, final_weights: FArr
) -> tuple[bool, str]:
    """Turn a run whose weights overflowed or became NaN into a failure."""
    if failure_state or np.all(np.isfinite(final_weights)):
        return failure_state, error_message
    logger.info(NON_FINITE_WEIGHTS_MESSAGE)
    return True, NON_FINITE_WEIGHTS_MESSAGE


def weighting_elastic_with_penalty_growth(
    *,
    method: str,
    mean_population_moments: FArr,
    x_sample: AnyArray,
    weights0: FArr,
    options: dict[str, Any],
) -> shared.WeightingResults:
    """Rerun elastic mode with a larger penalty while that matches more moments."""

    def solve_with(extra_options: dict[str, Any]) -> shared.WeightingResults:
        return weighting_elastic(
            method=method,
            mean_population_moments=mean_population_moments,
            x_sample=x_sample,
            weights0=weights0,
            options={**options, **extra_options},
        )

    column_scale = compute_moment_scale(x_sample, weights0 / np.sum(weights0))
    max_steps = options.get("max_steps", 100)
    eta: float = options.get("eta", DEFAULT_ELASTIC_ETA)
    best = solve_with({})
    steps_used = best.n_iterations
    can_grow = "eta" not in options
    while (
        can_grow
        and penalty_is_too_small(best)
        and larger_penalty_could_help(method, best, x_sample, weights0, options)
        and eta < MAX_ELASTIC_ETA
        and steps_used < max_steps
    ):
        eta *= ETA_GROWTH_FACTOR
        logger.info(f"Moments still violated, rerunning with eta = {eta}.")
        retry = solve_with({"eta": eta, "max_steps": max_steps - steps_used})
        steps_used += retry.n_iterations
        if not retry.converged:
            break
        can_grow = scaled_violation(
            retry, column_scale
        ) < VIOLATION_SHRINK_FACTOR * scaled_violation(best, column_scale)
        best = retry
    best.n_iterations = steps_used
    return best


def penalty_is_too_small(result: shared.WeightingResults) -> bool:
    """Check for a converged run with a moment whose slack multiplier is at zero."""
    slack_multipliers = result.moment_slack_multipliers_estimate
    if not result.converged or slack_multipliers is None:
        return False
    return bool(np.min(slack_multipliers) < SATURATED_SLACK_MULTIPLIER)


def larger_penalty_could_help(
    method: str,
    result: shared.WeightingResults,
    x_sample: AnyArray,
    weights0: FArr,
    options: dict[str, Any],
) -> bool:
    """Rule out a rerun when no eta could cut the violation by the shrink factor."""
    column_scale = compute_moment_scale(x_sample, weights0 / np.sum(weights0))
    needed_drop = (1 - VIOLATION_SHRINK_FACTOR) * scaled_violation(result, column_scale)
    lower, upper = options["bounds"]
    if method == "eb":
        lower = 0.0 if lower is None else max(lower, 0.0)
    return largest_possible_drop(result, x_sample, weights0, lower, upper) > needed_drop


def largest_possible_drop(
    result: shared.WeightingResults,
    x_sample: AnyArray,
    weights0: FArr,
    lower: Optional[float],
    upper: Optional[float],
) -> float:
    """Bound, by duality, how far any eta could cut the scaled moment violation."""
    multipliers, eta = result.equality_multipliers_estimate, result.eta
    if multipliers is None or eta is None:
        return np.inf
    ratios = result.new_weights / weights0
    pull = weights0 * (x_sample @ multipliers) / eta
    upward, downward = np.maximum(pull, 0.0), np.minimum(pull, 0.0)
    if (upper is None and upward.any()) or (lower is None and downward.any()):
        return np.inf
    room_above = 0.0 if upper is None else float(np.sum((upper - ratios) * upward))
    room_below = 0.0 if lower is None else float(np.sum((lower - ratios) * downward))
    return room_above + room_below


def scaled_violation(result: shared.WeightingResults, column_scale: FArr) -> float:
    """Sum the moment violations in units of each column's root mean square."""
    return float(np.sum(np.abs(result.constraint_violations) / column_scale))


def weighting_elastic(
    *,
    method: str = "eb",
    mean_population_moments: FArr,
    x_sample: AnyArray,
    weights0: FArr,
    options: Optional[dict[str, Any]] = None,
) -> shared.WeightingResults:
    """Weighting (EB or GREG) with bound constraints."""
    time_elapsed = timer()

    if not options:
        options = {}

    bounds_tuple: tuple[Optional[float], Optional[float]] = options.get(
        "bounds", (0.0, None)
    )

    n, k = x_sample.shape
    logger.info("Elastic-Mode Bounded Weighting: Sanders (2024)")
    logger.info(f"Input matrix is sparse? {sp.issparse(x_sample)}")
    logger.info(f"Problem Size: {n} rows, {k} moments")
    logging_header()

    weight_scale = np.mean(weights0)
    scaled_weights0 = weights0 / weight_scale

    if sp.issparse(x_sample):
        x_sample = sparse_array(x_sample)

    column_scale = compute_moment_scale(
        x_sample, scaled_weights0 / np.sum(scaled_weights0)
    )
    A_mat = shared.chain_dot(
        sp.diags_array(scaled_weights0, format=sp_fmt_flag),
        x_sample,
        sp.diags_array(1 / column_scale, format=sp_fmt_flag),
    )
    agg_population_moments = (
        mean_population_moments * np.sum(scaled_weights0) / column_scale
    )
    moment_scale = np.sum(scaled_weights0)

    A_ineq, bounds = build_bound_constraints(method, bounds_tuple, n)

    ratio = np.array(options.get("initial_ratio_guess", np.ones(n)), dtype=np.float64)
    if np.any(A_ineq.T.dot(ratio) - bounds <= 0):
        raise ValueError("Initial values must lie inside bounds.")

    multipliers_eq = np.zeros(k)
    multipliers_ineq = np.zeros(len(bounds)) + 0.05

    cv = A_mat.T.dot(ratio) - agg_population_moments
    eq_violations_plus = np.zeros(k) + 0.01
    eq_violations_plus[cv < 0] = -cv[cv < 0] + 0.01

    eq_violations_minus = np.zeros(k) + 0.01
    eq_violations_minus[cv > 0] = cv[cv > 0] + 0.01

    lm_eqslack_plus = np.ones(k)
    lm_eqslack_minus = np.ones(k)

    slacks = A_ineq.T.dot(ratio) - bounds

    eta: float = options.get("eta", DEFAULT_ELASTIC_ETA)

    failure_state = True
    status: dict[str, Any] = {
        "n_steps": -1,
        "f_val": 0.0,
        "norm_Ce": np.array(np.inf),
        "norm_Cd": np.array(np.inf),
        "primal_step_size": np.inf,
        "optimality_violation": np.inf,
        "backtrack": 1.0,
    }

    def calc_optimality_violation(*args: FArr) -> FArr:
        with np.errstate(over="ignore"):
            out: FArr = np.sqrt(np.sum(np.concatenate(args) ** 2))
        return out

    primal_change = np.full(n, np.inf)
    dual_step_eq: FArr = np.full(k, np.inf)
    backtrack = 1.0
    dot = linalg_compat.dot_product_mkl
    optimality_criterion = options.get(
        "optimality_criterion", DEFAULT_OPTIMALITY_CRITERION
    )
    error_message = ""
    n_steps = 0
    symmetric_solver = linalg_compat.make_symmetric_solver()
    while True:
        if method == "eb":
            f_val, grad, inverse_hess_diag = shared.ebw_criterion(
                ratio, scaled_weights0
            )
        else:
            f_val, grad, inverse_hess_diag = shared.greg_criterion(
                ratio, scaled_weights0
            )
        Cd = 1 / eta * grad - dot(A_mat, multipliers_eq) - dot(A_ineq, multipliers_ineq)
        Ce = (
            dot(A_mat.T, ratio)
            - agg_population_moments
            + eq_violations_plus
            - eq_violations_minus
        )
        Ci = dot(A_ineq.T, ratio) - slacks - bounds
        Cu = 1.0 - multipliers_eq - lm_eqslack_plus
        Cv = 1.0 + multipliers_eq - lm_eqslack_minus
        Clu = eq_violations_plus * lm_eqslack_plus
        Clv = eq_violations_minus * lm_eqslack_minus
        Cs = slacks * multipliers_ineq

        optimality_violation = calc_optimality_violation(
            Cd,
            Ce / moment_scale,
            Ci,
            Cu,
            Cv,
            Clu / moment_scale,
            Clv / moment_scale,
            Cs,
        )

        status = {
            "n_steps": status["n_steps"] + 1,
            "f_val": f_val,
            "norm_Ce": np.linalg.norm(Ce),
            "norm_Cd": np.linalg.norm(Cd),
            "primal_step_size": np.linalg.norm(primal_change),
            "dual_step_size": np.linalg.norm(dual_step_eq),
            "optimality_violation": optimality_violation,
            "backtrack": backtrack,
        }
        log_status(status)

        alternate_optimality_violation = calc_optimality_violation(
            _dual_map(
                method,
                ratio,
                eta,
                A_mat,
                multipliers_eq,
                multipliers_ineq,
                A_ineq,
                scaled_weights0,
            ),
            Ce / moment_scale,
            Ci,
            Cu,
            Cv,
            Clu / moment_scale,
            Clv / moment_scale,
            Cs,
        )

        if (
            min(float(optimality_violation), float(alternate_optimality_violation))
            < optimality_criterion
        ):
            failure_state = False
            logger.info("Optimality converged.")
            break
        if n_steps >= (max_steps := options.get("max_steps", 100)):
            error_message = f"Max steps {max_steps} exceeded."
            logger.info(error_message)
            failure_state = True
            break

        h_tilde_diag: FArr = 1 / eta * 1 / inverse_hess_diag + compute_bound_curvature(
            multipliers_ineq, slacks, n
        )

        inv_h_sqrt = sp.diags_array(np.sqrt(1 / h_tilde_diag), format=sp_fmt_flag)
        AtHA_sqrt = linalg_compat.dot_product_mkl(inv_h_sqrt, A_mat)
        AtHA = compute_gram_for_solver(AtHA_sqrt, allow_cast=True)

        lhs = AtHA + sp.diags_array(
            eq_violations_plus / lm_eqslack_plus
            + eq_violations_minus / lm_eqslack_minus,
            format=sp_fmt_flag,
        )

        def compute_regularization_term(
            Cd: FArr,
            Ce: FArr,
            h_tilde_diag: FArr,
            lhs: AnyArray,
            eta: float,
            scaled_weights0: FArr,
        ) -> float:
            """
            Compute the term to deal with collinearity.

            Not as necessary here as above as the slacks help with regularization.
            Opus 5.5 did testing of various approaches and recommended this one.
            """
            stationarity = np.sum(Cd**2 / h_tilde_diag)
            moments = np.sum(Ce**2 / lhs.diagonal())
            nu_k = np.sqrt(eta * (stationarity + moments) / np.sum(scaled_weights0))
            theta = 1e-6
            delta = 1.0
            return float(max(1e-12, theta * nu_k**delta))

        dual_step_penalty = compute_regularization_term(
            Cd, Ce, h_tilde_diag, lhs, eta, scaled_weights0
        )
        newton_system = FactoredElasticSystem(lhs, dual_step_penalty, symmetric_solver)
        point = ElasticVariables(
            multipliers_eq=multipliers_eq,
            ratio=ratio,
            multipliers_ineq=multipliers_ineq,
            eq_violations_plus=eq_violations_plus,
            eq_violations_minus=eq_violations_minus,
            slacks=slacks,
            lm_eqslack_plus=lm_eqslack_plus,
            lm_eqslack_minus=lm_eqslack_minus,
        )
        residuals = ElasticResiduals(Cd=Cd, Ce=Ce, Ci=Ci, Cu=Cu, Cv=Cv)
        system = ElasticNewtonSystem(newton_system, h_tilde_diag, A_mat, A_ineq)

        affine = compute_elastic_newton_direction(
            point, residuals, _compute_complementarity(point), system
        )
        affine_primal_step, affine_dual_step = compute_largest_elastic_steps(
            point, affine, tau=1.0
        )
        direction = compute_elastic_newton_direction(
            point,
            residuals,
            compute_mehrotra_corrector_targets(
                point, affine, affine_primal_step, affine_dual_step
            ),
            system,
        )
        largest_primal_step, largest_dual_step = compute_largest_elastic_steps(
            point, direction, tau=FRACTION_TO_BOUNDARY
        )
        dual_step_eq = direction.multipliers_eq

        primal_change = direction.ratio * largest_primal_step

        ratio += direction.ratio * largest_primal_step
        slacks += direction.slacks * largest_primal_step
        multipliers_eq += direction.multipliers_eq * largest_dual_step
        multipliers_ineq += direction.multipliers_ineq * largest_dual_step
        eq_violations_plus += direction.eq_violations_plus * largest_primal_step
        eq_violations_minus += direction.eq_violations_minus * largest_primal_step
        lm_eqslack_plus += direction.lm_eqslack_plus * largest_dual_step
        lm_eqslack_minus += direction.lm_eqslack_minus * largest_dual_step
        n_steps += 1

        if shared.step_sizes_converged(
            options.get("step_tol", 1e-8),
            primal_change,
            dot(A_mat.T, primal_change) / moment_scale,
        ):
            relaxed_moment_violation = (
                dot(A_mat.T, ratio)
                - agg_population_moments
                + eq_violations_plus
                - eq_violations_minus
            )
            failure_state, error_message = summarize_step_size_stop(
                float(np.linalg.norm(relaxed_moment_violation / moment_scale)),
                optimality_criterion,
            )
            break

    symmetric_solver.release()
    with np.errstate(over="ignore"):
        final_weights = ratio * weights0
    failure_state, error_message = fail_on_non_finite_weights(
        failure_state, error_message, final_weights
    )
    logger.info(f"Time elapsed: {timer() - time_elapsed}")
    logger.info(f"Optimization completed, success?: {not failure_state}")

    if dumpfile := options.get("save_problem_data"):
        shared.dump_problem_to_zip(
            dumpfile, mean_population_moments, x_sample, weights0
        )
    if (dumpfile := options.get("save_failure_data")) and failure_state:
        shared.dump_problem_to_zip(
            dumpfile, mean_population_moments, x_sample, weights0
        )

    new_weights = final_weights if not failure_state else weights0
    results = shared.WeightingResults(
        new_weights=new_weights,
        failure_weights=final_weights,
        equality_multipliers_estimate=eta * multipliers_eq / column_scale,
        constraint_violations=weight_scale
        * column_scale
        * (A_mat.T.dot(ratio) - agg_population_moments),
        moment_slack_multipliers_estimate=np.concatenate(
            (lm_eqslack_plus, lm_eqslack_minus)
        ),
        converged=not failure_state,
        n_iterations=n_steps,
        error_message=error_message,
        eta=eta,
    )
    return results


class ElasticVariables(NamedTuple):
    """A point (or a Newton step) for every variable of the elastic-mode system."""

    multipliers_eq: FArr
    ratio: FArr
    multipliers_ineq: FArr
    eq_violations_plus: FArr
    eq_violations_minus: FArr
    slacks: FArr
    lm_eqslack_plus: FArr
    lm_eqslack_minus: FArr


class ElasticResiduals(NamedTuple):
    """The KKT residuals that do not involve complementarity."""

    Cd: FArr
    Ce: FArr
    Ci: FArr
    Cu: FArr
    Cv: FArr


class ElasticComplementarity(NamedTuple):
    """Complementarity residuals (products, or products minus targets)."""

    eq_violations_plus: FArr
    eq_violations_minus: FArr
    slacks: FArr


class ElasticNewtonSystem(NamedTuple):
    """Holder for the whole system."""

    factored_system: FactoredElasticSystem
    h_tilde_diag: FArr
    A_mat: Any
    A_ineq: Any


ELASTIC_PRIMAL_BLOCKS = ("eq_violations_plus", "eq_violations_minus", "slacks")
ELASTIC_DUAL_BLOCKS = ("multipliers_ineq", "lm_eqslack_plus", "lm_eqslack_minus")
ELASTIC_COMPLEMENTARY_PAIRS = (
    ("eq_violations_plus", "lm_eqslack_plus"),
    ("eq_violations_minus", "lm_eqslack_minus"),
    ("slacks", "multipliers_ineq"),
)


class FactoredElasticSystem:
    """The penalized Newton matrix, factored once and solved for several RHS."""

    def __init__(
        self, lhs: AnyArray, penalty: float, symmetric_solver: linalg_compat.SymmetricSolver
    ) -> None:
        self.lhs = lhs
        self.penalty = penalty
        self.symmetric_solver = symmetric_solver
        self.is_factored = False
        self.dense_factor = (
            None if sp.issparse(lhs) else _factor_dense_with_retries(lhs, penalty)
        )

    def _solve(self, rhs: FArr) -> FArr:
        if self.dense_factor is not None:
            dense_solution: FArr = scipy.linalg.cho_solve(self.dense_factor, rhs)
            return dense_solution
        if self.is_factored:
            return self.symmetric_solver.solve_again(rhs)
        solution, self.penalty = self.symmetric_solver.solve(
            self.lhs, self.lhs.diagonal(), self.penalty, rhs
        )
        self.is_factored = True
        return solution


def _factor_dense_with_retries(lhs: AnyArray, penalty: float) -> Any:
    matrix = np.asarray(lhs)
    while True:
        try:
            return scipy.linalg.cho_factor(matrix + penalty * np.diag(np.diag(matrix)))
        except np.linalg.LinAlgError:
            penalty *= 10


def _compute_complementarity(point: ElasticVariables) -> ElasticComplementarity:
    return ElasticComplementarity(
        *(
            getattr(point, primal) * getattr(point, dual)
            for primal, dual in ELASTIC_COMPLEMENTARY_PAIRS
        )
    )


def compute_elastic_newton_direction(
    point: ElasticVariables,
    residuals: ElasticResiduals,
    complementarity: ElasticComplementarity,
    system: ElasticNewtonSystem,
) -> ElasticVariables:
    """Newton step with the complementarity residuals set to `complementarity`."""
    dot = linalg_compat.dot_product_mkl
    Cd, Ce, Ci, Cu, Cv = residuals
    Clu, Clv, Cs = complementarity
    u, v, s = point.eq_violations_plus, point.eq_violations_minus, point.slacks
    lu, lv, z = point.lm_eqslack_plus, point.lm_eqslack_minus, point.multipliers_ineq
    rhs = (
        Ce
        + (v / lv) * (Cv + Clv / v)
        - (u / lu) * (Cu + Clu / u)
        - shared.chain_dot(
            system.A_mat.T,
            sp.diags_array(1 / system.h_tilde_diag, format=sp_fmt_flag),
            Cd + system.A_ineq.dot(z / s * (Ci + Cs / z)),
        )
    )
    dual_step_eq = -system.factored_system._solve(rhs)
    r_step = (
        1
        / system.h_tilde_diag
        * (
            dot(system.A_mat, dual_step_eq) - Cd - dot(system.A_ineq, (Ci * z + Cs) / s)
        ).ravel()
    )
    l_i_step = z / s * (-dot(system.A_ineq.T, r_step) - Ci - Cs / z)
    u_step = (u / lu) * (dual_step_eq - (Cu + Clu / u))
    v_step = (v / lv) * (-dual_step_eq - (Cv + Clv / v))
    return ElasticVariables(
        multipliers_eq=dual_step_eq,
        ratio=r_step,
        multipliers_ineq=l_i_step,
        eq_violations_plus=u_step,
        eq_violations_minus=v_step,
        slacks=-(Cs + s * l_i_step) / z,
        lm_eqslack_plus=(-Clu - lu * u_step) / u,
        lm_eqslack_minus=(-Clv - lv * v_step) / v,
    )


def compute_elastic_step_lengths_by_block(
    point: ElasticVariables, direction: ElasticVariables, tau: float
) -> dict[str, float]:
    """Fraction-to-boundary step length for each block of positive variables."""
    return {
        name: shared.calculate_feasible_step_lengths(
            getattr(point, name), getattr(direction, name), tau=tau
        )
        for name in ELASTIC_PRIMAL_BLOCKS + ELASTIC_DUAL_BLOCKS
    }


def compute_largest_elastic_steps(
    point: ElasticVariables, direction: ElasticVariables, tau: float
) -> tuple[float, float]:
    """Largest primal and dual step lengths to keep the positive variables positive."""
    lengths = compute_elastic_step_lengths_by_block(point, direction, tau)
    return (
        min(lengths[name] for name in ELASTIC_PRIMAL_BLOCKS),
        min(lengths[name] for name in ELASTIC_DUAL_BLOCKS),
    )


def compute_mehrotra_corrector_targets(
    point: ElasticVariables,
    affine: ElasticVariables,
    affine_primal_step: float,
    affine_dual_step: float,
) -> ElasticComplementarity:
    """
    Complementarity residuals for Mehrotra's corrector step, block by block.

    x*y + dx_aff*dy_aff - sigma*mu, with sigma*mu from compute_centering_target.
    """
    residuals = []
    for primal, dual in ELASTIC_COMPLEMENTARY_PAIRS:
        x, y = getattr(point, primal), getattr(point, dual)
        dx, dy = getattr(affine, primal), getattr(affine, dual)
        target = compute_centering_target(
            x, y, x + affine_primal_step * dx, y + affine_dual_step * dy
        )
        residuals.append(x * y + dx * dy - target)
    return ElasticComplementarity(*residuals)


def compute_centering_target(
    primal: FArr, dual: FArr, affine_primal: FArr, affine_dual: FArr
) -> float:
    """
    Mehrotra's sigma * mu for one complementarity block.

    sigma = (mu_affine / mu)^3, capped at 1, where mu_affine is the average
    complementarity after the pure Newton (affine) step.
    """
    current = float(np.mean(primal * dual))
    predicted = float(np.mean(affine_primal * affine_dual))
    return min(1.0, (predicted / current) ** 3) * current


def compute_weighted_gram_for_solver(
    x_sample: AnyArray, row_weights: FArr, dot: Any
) -> AnyArray:
    """Calculate x' diag(row_weights) x in the layout from compute_gram_for_solver."""
    scaled_rows = dot(
        sp.diags_array(np.sqrt(row_weights), format=sp_fmt_flag), x_sample
    )
    return compute_gram_for_solver(scaled_rows)


def compute_gram_for_solver(matrix: AnyArray, allow_cast: bool = False) -> AnyArray:
    """
    Compute the Gram matrix.

    matrix' matrix: upper triangle if sparse (all SymmetricPatternSolver reads),
    full symmetric array if dense (for scipy.linalg.solve).
    """
    upper = linalg_compat.gram_matrix_mkl(matrix, cast=allow_cast)
    if sp.issparse(upper):
        return upper
    return upper + upper.T - np.diag(np.diag(upper))


def compute_bound_curvature(multipliers_ineq: FArr, slacks: FArr, n_obs: int) -> FArr:
    """
    Diagonal of A_ineq diag(multipliers_ineq / slacks) A_ineq.T.

    A_ineq from build_bound_constraints is [I], [-I] or [I, -I], so this is the
    sum of multipliers / slacks over the bound blocks (the signs square away).
    """
    return (multipliers_ineq / slacks).reshape(-1, n_obs).sum(axis=0)


def floor_hessian_diagonal(hessian_diagonal: FArr) -> FArr:
    """Keep the Marquardt scaling positive when a column of x_sample is all zero."""
    largest = float(np.max(hessian_diagonal))
    return np.maximum(hessian_diagonal, 1e-12 * (largest if largest > 0 else 1.0))


def compute_moment_scale(x_sample: AnyArray, q: FArr) -> FArr:
    """Root-mean-square size of each column of x_sample under q."""
    squares = (
        cast("SparseArr", x_sample).multiply(x_sample)
        if sp.issparse(x_sample)
        else x_sample**2
    )
    root_mean_square = np.sqrt(np.asarray(squares.T @ q).ravel())
    return np.where(root_mean_square > 0, root_mean_square, 1.0)


def duality_gap(
    method: str, wstar: FArr, dual_weights: FArr, x_times_lm: FArr, q: FArr
) -> float:
    """Bound how far the criterion at wstar is above its minimum when moments match."""
    with np.errstate(over="ignore", invalid="ignore"):
        if method == "eb":
            terms = wstar * (np.log(wstar / q) - x_times_lm) - wstar + dual_weights
        else:
            terms = 0.5 * (wstar - dual_weights) ** 2 / q
        return float(np.sum(terms))


def summarize_step_size_stop(
    moment_violation_norm: float, optimality_criterion: float
) -> tuple[bool, str]:
    """Return (failure_state, error_message) for a stop on small step sizes."""
    if moment_violation_norm < optimality_criterion:
        logger.info("Step sizes converged.")
        return False, ""
    error_message = (
        "Step sizes converged, but moment violation "
        f"{moment_violation_norm:.2e} exceeds optimality_criterion."
    )
    logger.info(error_message)
    return True, error_message


def build_bound_constraints(
    method: str, bounds: tuple[float | None, float | None], n: int
) -> tuple[SparseArr, FArr]:
    """Construct the bound constraint A matrices."""
    lower, upper = bounds
    if method == "eb":
        lower = 0.0 if lower is None else max(lower, 0.0)
    if lower is None and upper is None:
        raise ValueError("At least one bound is required. Omit 'bounds' for unbounded.")
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError("Lower bound must be below the upper bound.")
    identity = sp.eye_array(n, format=sp_fmt_flag)
    if upper is None:
        return identity, np.full(n, lower, dtype=np.float64)
    if lower is None:
        return -identity, np.full(n, -upper, dtype=np.float64)
    two_sided = sp.block_array([[identity, -identity]], format=sp_fmt_flag)
    ineq: FArr = np.concatenate((np.full(n, lower), np.full(n, -upper)))
    return two_sided, ineq


def _dual_map(
    method: str,
    ratio: FArr,
    eta: float,
    A_mat: AnyArray,
    multipliers_eq: FArr,
    multipliers_ineq: FArr,
    A_ineq: AnyArray,
    scaled_weights0: FArr,
) -> FArr:
    dot = linalg_compat.dot_product_mkl
    index: FArr = (
        eta
        * (dot(A_mat, multipliers_eq) + dot(A_ineq, multipliers_ineq))
        / scaled_weights0
    )
    with np.errstate(over="ignore"):
        implied_ratio: FArr = np.exp(index) if method == "eb" else 1 + index
    return implied_ratio - ratio


def logging_header() -> None:
    """Write the column headers to log."""
    logger.info(
        f"{'#':^5}{'Criterion':^14}{'||Eq. Const.||':^18}{'||FOC Lagr.||':^14}{'PrimalStepSize':^15}{'DualStepSize':^15}{'Opt. Violation.':^14}"
    )


def log_status(s: dict[str, Any]) -> None:
    """Log relevant problem statistics."""
    logger.info(
        f"{s['n_steps']:^5}{s['f_val']:^14.6f}{s['norm_Ce']:^18.6f}{s['norm_Cd']:^14.4f}{s['primal_step_size']:^15.8f}{s['dual_step_size']:^15.8f}{s['optimality_violation']:^14.8f}"
    )
