"""Expected payoffs and profit at expiration under a continuous price distribution."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags

from ..forecasts import NumericalForecast
from .execution import entry_costs


def hat_moments(basis, forecast):
    """Integrate the two hats and their product on each interval."""
    strikes = basis.strikes
    a, b = strikes[:-1], strikes[1:]
    h = b - a
    mass, first, second = forecast.interval_moments(strikes)

    # On [a, b] the two hats are 1-t and t, with t = (s-a)/h.
    right = (first - a * mass) / h
    left = mass - right
    cross = ((a + b) * first - second - a * b * mass) / h**2

    return left, right, cross


def payoff_moments(basis, forecast):
    """Assemble expected hat payoffs and the probability-weighted mass matrix."""
    left, right, cross = hat_moments(basis, forecast)
    # Each interior node receives contributions from both adjacent intervals.
    g = right[:-1] + left[1:]
    diagonal = (right - cross)[:-1] + (left - cross)[1:]
    off = cross[1:-1]
    matrix = diags([off, diagonal, off], [-1, 0, 1], format="csr")
    return g, matrix


def payoff_variance(weights, g, mass_matrix):
    """Fixed entry costs cancel from variance. Ignore tiny negative rounding errors."""
    second_moment = weights @ (mass_matrix @ weights)
    return max(0.0, second_moment - (weights @ g)**2)


def expected_payoffs(basis, distribution, points=()):
    """Accept an interval-moment forecast or an ordinary continuous distribution."""
    forecast = distribution if hasattr(distribution, "interval_moments") else NumericalForecast(distribution, points)
    return payoff_moments(basis, forecast)[0]


def expected_profit(basis, weights, premiums, g, fee=0, spread=0):
    """Expected payoff less net entry cost. Use spread=0.02 for a 2% full spread."""
    costs = entry_costs(basis.B @ weights, premiums, fee, spread)
    return weights @ g - costs.net


@dataclass(frozen=True)
class ForecastMoments:
    """Expected hat payoffs and their probability-weighted mass matrix."""
    g: np.ndarray
    mass_matrix: csr_matrix

    @classmethod
    def from_forecast(cls, basis, forecast):
        return cls(*payoff_moments(basis, forecast))

    def standard_deviation(self, weights):
        return np.sqrt(payoff_variance(weights, self.g, self.mass_matrix))

    @property
    def covariance(self):
        return self.mass_matrix.toarray() - np.outer(self.g, self.g)
