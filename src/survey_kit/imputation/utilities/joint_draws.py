"""
The random numbers for drawing group effects of several versions of the same
variable (pmm's match_on), so they go together: if a state's drawn effect on
earnings is high for this implicate, so is its effect on log earnings. Drawn
separately, a recipient would be matched at a point where no donors are.

Each version's own draws are exactly what they'd be alone. The normals behind
them are correlated as the versions' residuals are.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from ...utilities.random import RandomNumberGenerator


class _Normals:
    """An rng whose standard normals are a mix of other rngs'."""

    def __init__(self, shares: np.ndarray, rngs: list[np.random.Generator]):
        self._shares = shares
        #   (copies: each version starts from the beginning of the same numbers)
        self._normals = deepcopy(rngs)
        self._own = RandomNumberGenerator()

    def standard_normal(self, size=None):
        return sum(share * rng.standard_normal(size) for share, rng in zip(self._shares, self._normals))

    def __getattr__(self, name):
        return getattr(self._own, name)


class JointDraws:
    """rng(residuals), once for each version in turn (the same donors and groups each time)."""

    def __init__(self):
        self._residuals: list[np.ndarray] = []
        self._shares: list[np.ndarray] = []
        self._rngs: list[np.random.Generator] = []

    def rng(self, residuals: np.ndarray) -> _Normals:
        z = residuals - residuals.mean()
        sd = np.sqrt(np.mean(z**2))
        z = z / sd if sd > 0 else np.zeros_like(z)
        #   The next row of the correlation matrix's Cholesky factor
        shares = np.zeros(len(self._shares) + 1)
        for k, (other, row) in enumerate(zip(self._residuals, self._shares)):
            left = float(np.mean(z * other)) - shares[:k] @ row[:k]
            #   (0 if version k is a mix of the ones before it)
            shares[k] = left / row[k] if row[k] > 1e-6 else 0.0
        shares[-1] = np.sqrt(max(1 - shares[:-1] @ shares[:-1], 0))
        self._residuals.append(z)
        self._shares.append(shares)
        self._rngs.append(RandomNumberGenerator())
        return _Normals(shares, self._rngs)
