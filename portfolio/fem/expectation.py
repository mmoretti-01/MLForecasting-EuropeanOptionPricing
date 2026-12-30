"""Expected payoffs and profit at expiration under a continuous price distribution."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags

from ..forecasts import NumericalForecast
from .execution import MarketQuotes


def element_moments(basis, forecast):
    """Integrate adjacent basis functions a + b*s and c + d*s on every interval."""
    K, h = basis.strikes, basis.widths
    mass, first, second = forecast.interval_moments(np.r_[0, K, np.inf])

    # Left tail: (K0-s, 1). Interior: (1-t, t). Right tail: (1, s-Kn).
    a = np.r_[K[0], K[1:] / h, 1]
    b = np.r_[-1, -1 / h, 0]
    c = np.r_[1, -K[:-1] / h, -K[-1]]
    d = np.r_[0, 1 / h, 1]

    def product(a, b, c, d):
        return a*c*mass + (a*d + b*c)*first + b*d*second

    def assemble(left, right):
        # Each interval contributes to two adjacent coefficients along the last axis.
        values = np.zeros(left.shape[:-1] + (basis.dimension,))
        values[..., :-1] += left
        values[..., 1:] += right
        return values

    g = assemble(a*mass + b*first, c*mass + d*first)
    diagonal = assemble(product(a, b, a, b), product(c, d, c, d))
    return g, diagonal, product(a, b, c, d)


def payoff_moments(basis, forecast):
    """Expected basis payoffs and the tridiagonal mass matrix including both ramps."""
    g, diagonal, off = element_moments(basis, forecast)
    return g, diags([off, diagonal, off], [-1, 0, 1], format="csr")


def payoff_variance(weights, g, mass_matrix):
    """Fixed entry costs cancel from variance. Ignore tiny negative rounding errors."""
    second_moment = weights @ (mass_matrix @ weights)
    return max(0.0, second_moment - (weights @ g)**2)


def expected_payoffs(basis, distribution, points=()):
    """Accept an interval-moment forecast or an ordinary continuous distribution."""
    forecast = distribution if hasattr(distribution, "interval_moments") else NumericalForecast(distribution, points)
    return payoff_moments(basis, forecast)[0]


def expected_profit(basis, weights, premiums, g, fee=0, spread=0):
    """Expected profit for the call-only solver's interior heights."""
    costs = MarketQuotes.simulated(premiums, fee=fee, spread=spread).costs(basis.B @ weights)
    if len(g) == basis.dimension:
        g = g[2:-2]
    return weights @ g - costs.net


@dataclass(frozen=True)
class ForecastMoments:
    """Expected basis payoffs and their probability-weighted mass matrix."""
    g: np.ndarray
    mass_matrix: csr_matrix

    @classmethod
    def from_forecast(cls, basis, forecast):
        return cls(*payoff_moments(basis, forecast))

    def interior(self, basis):
        """Keep only interior hats until the call-only optimiser is replaced."""
        if len(self.g) == basis.elements - 1:
            return self
        return ForecastMoments(self.g[2:-2], self.mass_matrix[2:-2, 2:-2])

    def standard_deviation(self, weights):
        return np.sqrt(payoff_variance(weights, self.g, self.mass_matrix))

    @property
    def covariance(self):
        return self.mass_matrix.toarray() - np.outer(self.g, self.g)
