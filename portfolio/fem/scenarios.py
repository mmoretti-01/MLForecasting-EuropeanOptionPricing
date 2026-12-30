"""Revalue one fixed payoff across alternative physical forecasts."""

import numpy as np

from ..forecasts import LognormalForecast
from .expectation import element_moments


def scenario_grid(basis, result, years, means, volatilities):
    """Rows vary annual volatility. Columns vary the expected expiration price."""
    means = np.asarray(means, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    if np.any(means <= 0) or np.any(volatilities <= 0) or years <= 0:
        raise ValueError("Scenario means, volatilities and time to expiry must be positive.")

    w = basis._coefficients(result.weights)
    profit = np.empty((len(volatilities), len(means)))
    risk = np.empty_like(profit)

    # Evaluate all means in one row together. The final axis runs over strike intervals.
    for i, volatility in enumerate(volatilities):
        forecast = LognormalForecast(means[:, None], volatility, years)
        g, diagonal, off = element_moments(basis, forecast)
        payoff = g @ w
        # Each off-diagonal product appears twice in the quadratic form.
        second = diagonal @ (w**2) + 2 * (off @ (w[:-1] * w[1:]))
        profit[i] = payoff - result.costs.net
        risk[i] = np.sqrt(np.maximum(0, second - payoff**2))

    return profit, risk
