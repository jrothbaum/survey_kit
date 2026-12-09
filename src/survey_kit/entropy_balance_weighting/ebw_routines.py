"""
Entry points from before the accelerated-weighting merge.

The algorithm now lives in weighting_routines.weight() (Sanders'
accelerated-weighting rewrite of entropy_balance_weighting). These wrappers
keep the old names and option keys working for existing callers.
"""

from __future__ import annotations

from . import shared
from .typing import Any, AnyArray, FArr, Optional
from .weighting_routines import KNOWN_OPTIONS, weight

#   Old option name -> new option name
_RENAMED_OPTIONS = {"optimality_violation": "optimality_criterion"}
#   Accepted (and ignored) by the old routines; weight() rejects unknown keys
_IGNORED_OPTIONS = frozenset({"dense", "dual_only"})


def translate_options(options: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Map pre-merge option keys onto the keys weight() accepts."""
    out: dict[str, Any] = {}
    for key, value in (options or {}).items():
        if key in _IGNORED_OPTIONS:
            continue
        new_key = _RENAMED_OPTIONS.get(key, key)
        if new_key in out and key != new_key:
            raise ValueError(f"Both '{key}' and '{new_key}' were passed.")
        out[new_key] = value
    if isinstance(out.get("bounds"), list):
        out["bounds"] = tuple(out["bounds"])
    return out


def entropy_balance(
    mean_population_moments: FArr,
    x_sample: AnyArray,
    weights0: FArr,
    options: Optional[dict[str, Any]] = None,
) -> shared.WeightingResults:
    """
    Entropy balance weighting: weight(method="eb", ...) with pre-merge option keys.

    With options["bounds"] set this runs the bounded (elastic) problem,
    as before.
    """
    return weight(
        method="eb",
        mean_population_moments=mean_population_moments,
        x_sample=x_sample,
        weights0=weights0,
        options=translate_options(options),
    )


def entropy_balance_elastic(
    mean_population_moments: FArr,
    x_sample: AnyArray,
    weights0: FArr,
    options: Optional[dict[str, Any]] = None,
) -> shared.WeightingResults:
    """
    Bounded (elastic-mode) entropy balance weighting.

    The old routine defaulted to bounds (0, None) when none were given;
    weight() only takes the elastic path when bounds are set, so that
    default is filled in here.
    """
    translated = translate_options(options)
    if not translated.get("bounds"):
        translated["bounds"] = (0.0, None)
    return weight(
        method="eb",
        mean_population_moments=mean_population_moments,
        x_sample=x_sample,
        weights0=weights0,
        options=translated,
    )


__all__ = [
    "KNOWN_OPTIONS",
    "entropy_balance",
    "entropy_balance_elastic",
    "translate_options",
    "weight",
]
