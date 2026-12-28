"""Terminal price forecasts. Each interval moment includes the probability of that interval."""

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr
from scipy.stats import lognorm


class LognormalForecast:
    def __init__(self, mean, volatility, years):
        self.mean = mean
        self.volatility = volatility
        self.years = years
        self.sigma = volatility * np.sqrt(years)
        self.scale = mean * np.exp(-self.sigma**2 / 2)
        self.distribution = lognorm(s=self.sigma, scale=self.scale)

    def interval_moments(self, strikes):
        """Integrate 1, s and s² against the lognormal density between adjacent strikes."""
        with np.errstate(divide="ignore"):
            z = np.log(np.maximum(strikes, 0) / self.scale) / self.sigma

        def probability(shift):
            lower, upper = z[..., :-1] - shift, z[..., 1:] - shift
            # In the upper tail subtract survival probabilities to avoid rounding both CDFs to one.
            return np.where(lower > 0, ndtr(-lower) - ndtr(-upper), ndtr(upper) - ndtr(lower))

        mass = probability(0)
        first = self.mean * probability(self.sigma)
        second = self.mean**2 * np.exp(self.sigma**2) * probability(2 * self.sigma)
        return mass, first, second


class NumericalForecast:
    """Fallback for continuous distributions with a pdf."""

    def __init__(self, distribution, points=()):
        self.distribution = distribution
        self.points = points

    def interval_moments(self, strikes):
        def integrand(s):
            return np.array([1, s, s**2]) * self.distribution.pdf(s)

        return np.array([quad_vec(integrand, a, b, points=self.points)[0] for a, b in zip(strikes, strikes[1:])]).T
