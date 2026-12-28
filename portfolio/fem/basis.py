"""Piecewise linear payoffs on uniform or irregular strike grids."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import diags

from ..risk import ProfitProfile


@dataclass(frozen=True)
class PayoffBasis:
    minimum_strike: float
    maximum_strike: float
    elements: int
    _grid: tuple[float, ...] = ()

    def __post_init__(self):
        if self.elements < 2 or self.maximum_strike <= self.minimum_strike:
            raise ValueError("Choose increasing strike bounds and at least two elements.")

    @classmethod
    def from_strikes(cls, strikes):
        """Keep the supplied ordering so every strike stays aligned with its quotes."""
        grid = np.asarray(strikes, dtype=float)
        if grid.ndim != 1 or len(grid) < 3 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
            raise ValueError("Provide at least three finite, strictly increasing strikes.")
        return cls(grid[0], grid[-1], len(grid) - 1, tuple(grid))

    @property
    def strikes(self):
        if self._grid:
            return np.asarray(self._grid)
        return np.linspace(self.minimum_strike, self.maximum_strike, self.elements + 1)

    @property
    def widths(self):
        return np.diff(self.strikes)

    @property
    def h(self):
        if self._grid and not np.allclose(self.widths, self.widths[0]):
            raise ValueError("Use widths for a non-uniform grid.")
        return (self.maximum_strike - self.minimum_strike) / self.elements

    @property
    def centres(self):
        return self.strikes[1:-1]

    @cached_property
    def B(self):
        """Map interior payoff heights to call quantities at all strikes."""
        n = self.elements
        h = self.widths
        left, right = 1 / h[:-1], 1 / h[1:]
        return diags([left, -left - right, right], [0, -1, -2], shape=(n + 1, n - 1), format="csr")

    @cached_property
    def M(self):
        """Mass matrix of the overlapping unit hats."""
        h = self.widths
        diagonal = (h[:-1] + h[1:]) / 3
        off = h[1:-1] / 6
        return diags([off, diagonal, off], [-1, 0, 1], format="csr")

    def norm(self, weights):
        """L² norm of the gross payoff over the strike grid."""
        return np.sqrt(weights @ (self.M @ weights))

    def hat(self, spot, centre):
        strikes = self.strikes
        i = np.searchsorted(strikes, centre)
        if i == 0 or i >= self.elements or strikes[i] != centre:
            raise ValueError("A hat must be centred on an interior strike.")
        return np.interp(spot, strikes[i-1:i+2], [0, 1, 0])

    def payoff(self, spot, weights):
        """Interpolate signed payoff heights with zero at and beyond both boundaries."""
        return np.interp(spot, self.strikes, [0, *weights, 0])

    def profit_profile(self, weights, cost):
        """Gross payoff vanishes on both tails, leaving only the net entry cost."""
        spots = np.r_[0, self.strikes]
        profits = np.r_[0, 0, weights, 0] - cost
        return ProfitProfile(spots, profits)
