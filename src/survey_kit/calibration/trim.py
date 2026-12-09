from __future__ import annotations
from typing import TYPE_CHECKING

import narwhals as nw

from ..utilities.dataframe import lazy_backend, safe_height
from ..serializable import Serializable

from .. import logger

if TYPE_CHECKING:
    from .calibration import Calibration


class Trim(Serializable):
    """
    Weight trimming parameters for calibration.

    Calibration alternates calibrating and trimming: after each calibration
    pass, weights beyond the trim limits are clamped to the trim point, and the
    weights are calibrated again from there. This repeats until a calibration
    pass leaves no weight beyond the (gradually loosening) limits, or
    Calibration's iterations_loop loops have run. The last loop never trims, so
    the weights returned always come from a calibration pass and meet the
    targets; if they are still outside the limits, a warning is logged.
    Trimming limits extreme weights (lowering the variance of weighted
    estimates) by moving the solution toward less extreme weights, not by
    giving up on the targets.

    Limits are on each weight relative to the mean weight. During a run,
    Calibration keeps the weights summing to the number of rows (mean 1), and
    min_val / max_val are compared to those weights directly, so max_val=5.0
    means "5 times the average weight", whatever the scale of the base weights.
    They are not ratios to each observation's own base weight.

    Parameters
    ----------
    trim : bool, optional
        Whether to apply trimming. Default is False.
    min_val : float, optional
        Smallest allowed weight, relative to the mean weight. Default is 0.05.
    max_val : float, optional
        Largest allowed weight, relative to the mean weight. Default is 5.0.
    step : float, optional
        How far the trim point moves inside the limits per iteration: on
        iteration i, weights are trimmed to max_val * (1 - i * step) and
        min_val * (1 + i * step), leaving room for the next calibration pass to
        push them back out. Default is 0.02.
    tolerance_step : float, optional
        How much the trigger loosens per iteration: on iteration i, trimming
        happens only if some weight is above max_val * (1 + i * tolerance_step)
        or below min_val * (1 - i * tolerance_step). Default is 0.01.
    ignore_n : int, optional
        Trim at a limit only if more than this many weights are beyond it, so a
        few outliers don't trigger trimming. Default is 0 (always trim).
    strict : bool, optional
        Make min_val / max_val hard limits on the returned weights. After the
        usual calibrate-and-trim loop, any weight still outside
        [min_val, max_val] (relative to the mean) is clamped to it, and the
        weights are not recalibrated afterwards, so the targets may be missed.
        run() then reports converged=False if they are missed by more than the
        calibration tolerance. Default is False: the returned weights always
        come from a calibration pass, and may end slightly outside the limits.

    Examples
    --------
    >>> from survey_kit.calibration import Calibration
    >>> from survey_kit.calibration.trim import Trim
    >>>
    >>> trim = Trim(trim=True, min_val=0.2, max_val=4.0)
    >>> cal = Calibration(
    >>>     df=df, moments=moments, weight="base_weight", iterations_loop=10
    >>> )
    >>> results = cal.run(trim=trim)

    Trimming that ignores a few outliers and moves the trim point in faster:

    >>> trim = Trim(trim=True, min_val=0.1, max_val=5.0, ignore_n=5, step=0.03)

    Notes
    -----
    - Works with every aggregation ("Combined", "Sequential", "Both"), with or
      without bounds passed to run(). Bounds restrict each weight's ratio to
      its own base weight inside the solver; Trim limits each weight relative
      to the mean weight, between passes.
    - With aggregation="Sequential", the loop also continues until the targets
      are within the calibration tolerance.
    - Without strict, the loop stops once a pass is within the trigger limits,
      which loosen by tolerance_step per loop, so the returned weights can be
      slightly outside min_val / max_val. tolerance_step=0 keeps the trigger at
      the limits themselves (more loops; a warning if they can't be reached).
    - Trimming is applied before the final weights are scaled to the base
      weights' total (or Calibration's weight_total), which doesn't change the
      weights relative to the mean.
    """

    _save_suffix = "calibration_trim"

    def __init__(
        self,
        trim: bool = False,
        min_val: float = 0.05,
        max_val: float = 5.0,
        step: float = 0.02,
        tolerance_step: float = 0.01,
        ignore_n: int = 0,
        strict: bool = False,
    ):
        if trim and not min_val <= 1 <= max_val:
            #   Limits are relative to the mean weight, which always lies
            #       between the smallest and largest weight
            message = (
                "Trim limits are relative to the mean weight, so they need "
                f"min_val <= 1 <= max_val - passed ({min_val}, {max_val})"
            )
            logger.error(message)
            raise ValueError(message)
        self.trim = trim
        self.strict = strict
        self.min_val = min_val
        self.max_val = max_val
        self.step = step
        self.tolerance_step = tolerance_step
        self.ignore_n = ignore_n

    def trim_in_loop(self, c: Calibration, iLoop: int, nLoops: int):
        # Complete unless set to false later
        bComplete = True

        #   Check if the weights need trimming. Never on the last loop: the
        #       weights returned come from a calibration pass, so they meet
        #       the targets (see final_limit_check for a warning if they still
        #       exceed the limits)
        if self.trim and iLoop < nLoops - 1:
            # Check min and max weight
            max_weight = (
                nw.from_native(c.df)
                .select(nw.col(c.final_weight).max())
                .collect()
                .item(0, 0)
            )
            min_weight = (
                nw.from_native(c.df)
                .select(nw.col(c.final_weight).min())
                .collect()
                .item(0, 0)
            )

            trim_limit_min, trim_limit_max = self.trigger_limits(iLoop)
            btrim_max = False
            btrim_min = False
            n_to_trim_max = 0
            n_to_trim_min = 0

            if max_weight > trim_limit_max:
                if self.ignore_n > 0:
                    n_to_trim_max = safe_height(
                        nw.from_native(c.df).filter(
                            nw.col(c.final_weight) > trim_limit_max
                        )
                    )

                    btrim_max = n_to_trim_max > self.ignore_n

                    if not btrim_max:
                        logger.info(
                            f"Max weight ({max_weight}) is greater than trim_max({trim_limit_max}), but NOT TRIMMING because only {n_to_trim_max} need trimming against a passed limit of {self.ignore_n}"
                        )
                else:
                    btrim_max = True

            if min_weight < trim_limit_min:
                if self.ignore_n > 0:
                    n_to_trim_min = safe_height(
                        nw.from_native(c.df).filter(
                            nw.col(c.final_weight) < trim_limit_min
                        )
                    )

                    btrim_min = n_to_trim_min > self.ignore_n

                    if not btrim_min:
                        logger.info(
                            f"Min weight ({min_weight}) is less than trim_min({trim_limit_min}), but NOT TRIMMING because only {n_to_trim_min} need trimming against a passed limit of {self.ignore_n}"
                        )
                else:
                    btrim_min = True

            if btrim_max:
                bComplete = False

                trim_at = self.max_val * (1 - iLoop * self.step)

                logger.info(
                    f"Max weight ({max_weight}) is greater than trim_max({trim_limit_max}), trimming to {trim_at}"
                )

                if n_to_trim_max > 0:
                    logger.info(f"     {n_to_trim_max} need trimming")

                c.df = (
                    nw.from_native(c.df)
                    .with_columns(
                        (
                            nw.when(nw.col(c.final_weight) > trim_at)
                            .then(nw.lit(trim_at))
                            .otherwise(nw.col(c.final_weight))
                            .alias(c.final_weight)
                        )
                    )
                    .to_native()
                )

            if btrim_min:
                bComplete = False
                trim_at = self.min_val * (1 + iLoop * self.step)

                logger.info(
                    f"Min weight ({min_weight}) is less than trim_min({trim_limit_min}), trimming to {trim_at}"
                )

                if n_to_trim_min > 0:
                    logger.info(f"     {n_to_trim_min} need trimming")

                c.df = (
                    nw.from_native(c.df)
                    .with_columns(
                        (
                            nw.when(nw.col(c.final_weight) < trim_at)
                            .then(nw.lit(trim_at))
                            .otherwise(nw.col(c.final_weight))
                            .alias(c.final_weight)
                        )
                    )
                    .to_native()
                )

        return bComplete

    def trigger_limits(self, iLoop: int) -> tuple[float, float]:
        """(min, max) weight, relative to the mean, beyond which loop iLoop trims."""
        return (
            self.min_val * (1 - iLoop * self.tolerance_step),
            self.max_val * (1 + iLoop * self.tolerance_step),
        )

    def strict_clamp(self, c: Calibration, max_rounds: int = 100) -> bool:
        """
        Clamp the weights to [min_val, max_val] times the mean weight.

        Clamping moves the mean, so clamp and recompute the mean until every
        weight is within the limits of the mean it ends up with. Returns
        whether any weight changed.
        """
        c_weight = nw.col(c.final_weight)
        changed = False
        for _ in range(max_rounds):
            stats = (
                nw.from_native(c.df)
                .select(
                    c_weight.min().alias("min"),
                    c_weight.max().alias("max"),
                    c_weight.mean().alias("mean"),
                )
                .lazy()
                .collect()
            )
            mean = stats["mean"].item(0)
            lower = self.min_val * mean
            upper = self.max_val * mean
            slack = 1e-12 * abs(mean)
            if (
                stats["min"].item(0) >= lower - slack
                and stats["max"].item(0) <= upper + slack
            ):
                return changed
            changed = True
            c.df = lazy_backend(
                nw.from_native(c.df)
                .with_columns(c_weight.clip(lower, upper))
                .lazy()
                .collect(),
                c.nw_type,
            ).to_native()
        logger.warning(
            f"Strict trimming did not settle within the limits after {max_rounds} rounds."
        )
        return changed

    def final_limit_check(self, c: Calibration, iLoop: int) -> None:
        """Warn if the final (untrimmed, calibrated) weights exceed the limits."""
        if not self.trim:
            return
        c_weight = nw.col(c.final_weight)
        limits = (
            nw.from_native(c.df)
            .select(
                c_weight.min().alias("min"),
                c_weight.max().alias("max"),
                c_weight.mean().alias("mean"),
            )
            .lazy()
            .collect()
        )
        mean = limits["mean"].item(0)
        min_weight = limits["min"].item(0) / mean
        max_weight = limits["max"].item(0) / mean
        limit_min, limit_max = self.trigger_limits(iLoop)
        if min_weight < limit_min or max_weight > limit_max:
            logger.warning(
                "Trimming did not bring the calibrated weights within the trim "
                f"limits: min/mean = {min_weight}, max/mean = {max_weight}, "
                f"limits = ({limit_min}, {limit_max}). "
                "Try more loops (iterations_loop), wider limits, or bounds."
            )

    def __str__(self):
        return (
            f"trim           = {self.trim}"
            + "\n"
            + f"min_val        = {self.min_val}"
            + "\n"
            + f"max_val        = {self.max_val}"
            + "\n"
            + f"step           = {self.step}"
            + "\n"
            + f"tolerance_step = {self.tolerance_step}"
            + "\n"
            + f"ignore_n       = {self.ignore_n}"
            + "\n"
            + f"strict         = {getattr(self, 'strict', False)}"
        )
