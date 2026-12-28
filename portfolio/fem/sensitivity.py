"""Local changes in expected profit for a fixed portfolio (Chapter 7)."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from ..forecasts import LognormalForecast


@dataclass(frozen=True)
class ProfitSensitivities:
    """Coordinates are expiration mean and annual volatility in decimal units."""
    gradient: np.ndarray
    hessian: np.ndarray

    def first_order_change(self, delta_mean, delta_volatility):
        return self.gradient[0] * delta_mean + self.gradient[1] * delta_volatility

    def second_order_change(self, delta_mean, delta_volatility):
        linear = self.first_order_change(delta_mean, delta_volatility)
        curvature = self.hessian[0, 0] * delta_mean**2 + self.hessian[1, 1] * delta_volatility**2
        return linear + 0.5 * curvature + self.hessian[0, 1] * delta_mean * delta_volatility


def profit_sensitivities(basis, forecast: LognormalForecast, weights) -> ProfitSensitivities:
    """Hold trades and entry costs fixed while changing the physical forecast."""
    m = forecast.mean
    sigma = forecast.volatility
    if m <= 0 or sigma <= 0 or forecast.years <= 0:
        raise ValueError("Sensitivities require positive mean, annual volatility and time to expiry.")

    # A zero-strike call pays the underlying, so its mean derivative is one.
    strikes = basis.strikes
    positive = strikes > 0
    quantities = basis.B @ weights
    q = quantities[positive]
    root_t = np.sqrt(forecast.years)
    d1 = np.log(m / strikes[positive]) / (sigma * root_t) + 0.5 * sigma * root_t
    d2 = d1 - sigma * root_t
    density = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)

    # Sum the derivatives of the individual calls using their signed quantities.
    mean = q @ ndtr(d1) + quantities[~positive].sum()
    volatility = q @ (m * density * root_t)
    mean_mean = q @ (density / (m * sigma * root_t))
    mean_volatility = q @ (-density * d2 / sigma)
    volatility_volatility = q @ (m * density * root_t * d1 * d2 / sigma)

    gradient = np.array([mean, volatility])
    hessian = np.array([[mean_mean, mean_volatility], [mean_volatility, volatility_volatility]])
    return ProfitSensitivities(gradient, hessian)
