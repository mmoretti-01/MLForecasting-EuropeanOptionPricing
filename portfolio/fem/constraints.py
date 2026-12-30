"""Chapter 8. Build the joint portfolio problem in payoff and instrument units."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, eye, hstack

from .basis import PayoffBasis
from .execution import MarketQuotes
from .expectation import ForecastMoments


@dataclass(frozen=True)
class TradingLimits:
    max_quantity: float  # Simulated options only. Archived quotes supply their own sizes.
    max_loss: float
    max_purchase: float | None = None
    max_std: float | None = None
    max_spot: float | None = None


@dataclass(frozen=True)
class PortfolioProblem:
    """Minimise objective @ z with replication @ z = 0 and A @ z <= b."""
    objective: np.ndarray
    replication: csr_matrix
    A: np.ndarray
    b: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    steps: np.ndarray
    covariance: np.ndarray | None
    max_std: float | None
    delivery: bool = False


def build_problem(basis: PayoffBasis, market: MarketQuotes, forecast: ForecastMoments, limits: TradingLimits):
    """z = [weights, purchases, sales]. Both trade blocks contain calls, puts, then spot."""
    market.check_grid(basis)
    m, n = basis.A.shape
    if forecast.g.shape != (m,):
        raise ValueError("Use the full forecast moments including both tails.")
    if any(value < 0 for value in vars(limits).values() if value is not None):
        raise ValueError("Trading limits must be nonnegative.")

    # Match payoff heights and both exterior slopes.
    replication = hstack([eye(m), -basis.A + basis.fees, basis.A + basis.fees], format="csr")
    buy, sell = market.execution_prices()
    if buy.shape != (n,) or not np.isfinite(market.spot) or market.spot <= 0:
        raise ValueError("Provide quotes for each strike and a positive spot price.")

    # Unavailable sides have zero capacity. Only options trade in lots.
    step = market.quantity_step
    call_buy, call_sell = np.split(market.calls.caps(step, limits.max_quantity), 2)
    put_buy, put_sell = np.split(market.puts.caps(step, limits.max_quantity), 2)
    buy_caps = np.r_[call_buy, put_buy, np.inf]
    sell_caps = np.r_[call_sell, put_sell, np.inf]
    buy_caps[~np.isfinite(buy)] = 0
    sell_caps[~np.isfinite(sell)] = 0
    lower = np.r_[np.full(m, -np.inf), np.zeros(2*n)]
    upper = np.r_[np.full(m, np.inf), buy_caps, sell_caps]
    increments = np.r_[np.full(n-1, step), 0.]
    steps = np.r_[np.zeros(m), increments, increments]

    # Minimise entry cost minus expected gross payoff.
    buy = np.where(buy_caps > 0, buy, 0.)
    sell = np.where(sell_caps > 0, sell, 0.)
    cost = np.r_[np.zeros(m), buy, -sell]
    objective = np.r_[-forecast.g, buy, -sell]

    # Net loss at every strike, fee breakpoint and zero.
    weights = np.eye(m, len(cost))
    at_zero = weights[1] + basis.minimum_strike * weights[0]
    losses = cost - np.vstack([weights[1:-1], at_zero])
    # A negative right slope would eventually breach any finite loss limit.
    # Express the slope in dollars per spot-sized move for the solver's absolute tolerance.
    A = np.vstack([losses, -market.spot * weights[-1]])
    b = np.r_[np.full(len(losses), limits.max_loss), 0.]

    # Spot purchases and short reserves both use entry spot plus the trading fee.
    if limits.max_purchase is not None:
        budget = np.r_[np.zeros(m), buy, np.zeros(n-1), buy[-1]]
        A = np.vstack([A, budget])
        b = np.r_[b, limits.max_purchase]
    if limits.max_spot is not None:
        exposure = np.zeros_like(cost)
        exposure[[m+n-1, -1]] = 1
        A = np.vstack([A, exposure])
        b = np.r_[b, limits.max_spot]

    # The risk cap acts on the weights alone: w.T @ covariance @ w <= max_std**2.
    return PortfolioProblem(objective, replication, A, b, lower, upper, steps, forecast.covariance, limits.max_std, basis.delivery)
