"""Revalue one fixed payoff across alternative physical forecasts."""

import numpy as np

from ..forecasts import LognormalForecast
from .expectation import hat_moments


def scenario_grid(basis, result, years, means, volatilities):
    """Rows vary annual volatility. Columns vary the expected expiration price."""
    means = np.asarray(means, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    if np.any(means <= 0) or np.any(volatilities <= 0) or years <= 0:
        raise ValueError("Scenario means, volatilities and time to expiry must be positive.")

    heights = np.r_[0, result.weights, 0]
    a, b = heights[:-1], heights[1:]
    profit = np.empty((len(volatilities), len(means)))
    risk = np.empty_like(profit)

    # Evaluate all means in one row together. The final axis runs over strike intervals.
    for i, volatility in enumerate(volatilities):
        forecast = LognormalForecast(means[:, None], volatility, years)
        left, right, cross = hat_moments(basis, forecast)
        payoff = (left * a + right * b).sum(axis=1)
        # On an interval P² = a²(1-t) + b²t - (a-b)²t(1-t).
        second = (left * a**2 + right * b**2 - cross * (a - b)**2).sum(axis=1)
        profit[i] = payoff - result.costs.net
        risk[i] = np.sqrt(np.maximum(0, second - payoff**2))

    return profit, risk
