"""Piecewise linear payoffs on uniform or irregular strike grids."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import csr_matrix, diags

from ..risk import ProfitProfile
from .settlement import DELIVERY_RATE, PREMIUM_CAP, daily_expiry, delivery_charge


@dataclass(frozen=True)
class PayoffBasis:
    """Weights are [left ramp, height at each knot, right ramp]."""

    minimum_strike: float
    maximum_strike: float
    elements: int
    _grid: tuple[float, ...] = ()
    _contracts: tuple[float, ...] = ()

    @classmethod
    def from_chain(cls, chain):
        return cls.from_strikes(chain.strikes, delivery=not daily_expiry(chain.expiry))

    @property
    def strikes(self):
        """Tradable strikes only. The interpolation grid also contains fee breakpoints."""
        return np.asarray(self._contracts) if self._contracts else self.knots

    @property
    def delivery(self):
        return bool(self._contracts)

    def __post_init__(self):
        if self.elements < 1 or not 0 < self.minimum_strike < self.maximum_strike < np.inf:
            raise ValueError("Choose increasing positive strikes and at least one interval.")

    @classmethod
    def from_strikes(cls, strikes, delivery=False):
        """Keep the supplied ordering so every strike stays aligned with its quotes."""
        grid = np.asarray(strikes, dtype=float)
        if grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
            raise ValueError("Provide at least two finite, strictly increasing strikes.")
        contracts = ()
        if delivery:
            # Both fee caps meet where rate * price = cap * intrinsic.
            contracts = tuple(grid)
            ratio = DELIVERY_RATE / PREMIUM_CAP
            grid = np.unique(np.r_[grid / (1 + ratio), grid, grid / (1 - ratio)])
        return cls(grid[0], grid[-1], len(grid) - 1, tuple(grid), contracts)

    @property
    def knots(self):
        if self._grid:
            return np.asarray(self._grid)
        return np.linspace(self.minimum_strike, self.maximum_strike, self.elements + 1)

    @property
    def widths(self):
        return np.diff(self.knots)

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
        return self.knots[1:-1]

    @property
    def A_call(self):
        K = self.strikes
        return np.vstack([np.zeros(len(K)), np.maximum(self.knots[:, None] - K, 0), np.ones(len(K))])

    @property
    def A_put(self):
        K = self.strikes
        return np.vstack([np.ones(len(K)), np.maximum(K - self.knots[:, None], 0), np.zeros(len(K))])

    @property
    def A_spot(self):
        return np.r_[-1, self.knots, 1]

    @cached_property
    def A(self):
        """Map signed quantities [calls by strike, puts by strike, spot] to payoff weights."""
        return np.column_stack([self.A_call, self.A_put, self.A_spot])

    @cached_property
    def fees(self):
        """Delivery weights per absolute option unit. Spot has no delivery fee."""
        fees = np.zeros_like(self.A)
        if self.delivery:
            fees[1:-1, :-1] = delivery_charge(self.knots[:, None], self.A[1:-1, :-1])
            fees[0, len(self.strikes):-1] = -DELIVERY_RATE
            fees[-1, :len(self.strikes)] = DELIVERY_RATE
        return fees

    @cached_property
    def B(self):
        """Map interior payoff heights to call quantities at all strikes."""
        if self.delivery:
            raise ValueError("The educational butterfly matrix requires a grid of traded strikes only.")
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
        strikes = self.knots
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
        # The Chapter 3 density projection uses only interior hats.
        if weights.shape == (self.elements - 1,):
            return np.pad(weights, 2)
        if weights.shape != (self.dimension,):
            raise ValueError("Supply one height per strike and two ramp coefficients.")
        return weights

    def payoff(self, spot, weights):
        """Interpolate between knots. The exterior slopes are -left and +right."""
        w = self._coefficients(weights)
        spot = np.asarray(spot, dtype=float)
        heights = np.interp(spot, self.knots, w[1:-1])
        left = w[0] * np.maximum(self.minimum_strike - spot, 0)
        right = w[-1] * np.maximum(spot - self.maximum_strike, 0)
        return heights + left + right

    def profit_profile(self, weights, cost):
        """Include the payoff at zero and the slope beyond the last strike."""
        w = self._coefficients(weights)
        spots = np.r_[0, self.knots]
        at_zero = w[1] + w[0] * self.minimum_strike
        profits = np.r_[at_zero, w[1:-1]] - cost
        return ProfitProfile(spots, profits, w[-1])
