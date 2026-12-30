"""Piecewise linear payoffs on uniform or irregular strike grids."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import csr_matrix, diags

from ..risk import ProfitProfile


@dataclass(frozen=True)
class PayoffBasis:
    """Weights are [left ramp, height at each strike, right ramp]."""

    minimum_strike: float
    maximum_strike: float
    elements: int
    _grid: tuple[float, ...] = ()

    def __post_init__(self):
        if self.elements < 1 or not 0 < self.minimum_strike < self.maximum_strike < np.inf:
            raise ValueError("Choose increasing positive strikes and at least one interval.")

    @classmethod
    def from_strikes(cls, strikes):
        """Keep the supplied ordering so every strike stays aligned with its quotes."""
        grid = np.asarray(strikes, dtype=float)
        if grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
            raise ValueError("Provide at least two finite, strictly increasing strikes.")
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
    def dimension(self):
        return self.elements + 3

    @property
    def h(self):
        if self._grid and not np.allclose(self.widths, self.widths[0]):
            raise ValueError("Use widths for a non-uniform grid.")
        return (self.maximum_strike - self.minimum_strike) / self.elements

    @property
    def centres(self):
        return self.strikes[1:-1]

    @property
    def A_call(self):
        K = self.strikes
        return np.vstack([np.zeros(len(K)), np.maximum(K[:, None] - K, 0), np.ones(len(K))])

    @property
    def A_put(self):
        K = self.strikes
        return np.vstack([np.ones(len(K)), np.maximum(K - K[:, None], 0), np.zeros(len(K))])

    @property
    def A_spot(self):
        return np.r_[-1, self.strikes, 1]

    @cached_property
    def A(self):
        """Map signed quantities [calls by strike, puts by strike, spot] to payoff weights."""
        return np.column_stack([self.A_call, self.A_put, self.A_spot])

    @cached_property
    def B(self):
        """Map interior payoff heights to call quantities at all strikes."""
        n = self.elements
        h = self.widths
        left, right = 1 / h[:-1], 1 / h[1:]
        return diags([left, -left - right, right], [0, -1, -2], shape=(n + 1, n - 1), format="csr")

    @cached_property
    def M(self):
        """Mass matrix of the interior hats."""
        if self.elements == 1:
            return csr_matrix((0, 0))
        h = self.widths
        diagonal = (h[:-1] + h[1:]) / 3
        off = h[1:-1] / 6
        return diags([off, diagonal, off], [-1, 0, 1], format="csr")

    def norm(self, weights):
        """Chapter 3 norm for interior hats only."""
        if len(weights) != self.elements - 1:
            raise ValueError("The unweighted norm here only applies to interior hats.")
        return np.sqrt(weights @ (self.M @ weights))

    def hat(self, spot, centre):
        strikes = self.strikes
        i = np.searchsorted(strikes, centre)
        if i == len(strikes) or strikes[i] != centre:
            raise ValueError("A hat must be centred on a strike.")
        if i == 0:
            return np.interp(spot, strikes[:2], [1, 0])
        if i == self.elements:
            return np.interp(spot, strikes[-2:], [0, 1])
        return np.interp(spot, strikes[i-1:i+2], [0, 1, 0])

    def _coefficients(self, weights):
        weights = np.asarray(weights, dtype=float)
        # Until the call-only solver is replaced, it supplies just the interior heights.
        if weights.shape == (self.elements - 1,):
            return np.pad(weights, 2)
        if weights.shape != (self.dimension,):
            raise ValueError("Supply one height per strike and two ramp coefficients.")
        return weights

    def payoff(self, spot, weights):
        """Interpolate between strikes. The exterior slopes are -left and +right."""
        w = self._coefficients(weights)
        spot = np.asarray(spot, dtype=float)
        heights = np.interp(spot, self.strikes, w[1:-1])
        left = w[0] * np.maximum(self.minimum_strike - spot, 0)
        right = w[-1] * np.maximum(spot - self.maximum_strike, 0)
        return heights + left + right

    def profit_profile(self, weights, cost):
        """Include the payoff at zero and the slope beyond the last strike."""
        w = self._coefficients(weights)
        spots = np.r_[0, self.strikes]
        at_zero = w[1] + w[0] * self.minimum_strike
        profits = np.r_[at_zero, w[1:-1]] - cost
        return ProfitProfile(spots, profits, w[-1])
