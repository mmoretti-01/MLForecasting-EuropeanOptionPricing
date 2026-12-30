"""Interior hats and call-only examples from Chapters 2–4."""

import numpy as np
from scipy.sparse import eye, hstack
from scipy.sparse.linalg import spsolve

from .fem.constraints import PortfolioProblem, TradingLimits
from .fem.execution import MarketQuotes
from .fem.solvers import solve
from .instruments import EuropeanCall
from .portfolio import Portfolio
from .positions import Position


def replicate_portfolio(basis, weights, expiry, premiums):
    """Supply one call premium per strike, in ascending strike order."""
    strikes = basis.strikes
    if len(premiums) != len(strikes):
        raise ValueError("Provide one call premium per strike, including both endpoints.")

    quantities = basis.B @ weights
    portfolio = Portfolio()
    for strike, quantity, premium in zip(strikes, quantities, premiums):
        if quantity != 0:
            portfolio.add(Position(EuropeanCall(strike, expiry), quantity, premium))
    return portfolio


def expected_profit(basis, weights, premiums, g, fee=0, spread=0):
    """Expected profit for the call-only solver's interior heights."""
    costs = MarketQuotes.simulated(premiums, fee=fee, spread=spread).costs(basis.B @ weights)
    if len(g) == basis.dimension:
        g = g[2:-2]
    return weights @ g - costs.net


def optimal_weights(basis, e, R):
    """Maximise expected profit for unit hat profits e and an L² norm limit R."""
    if R < 0:
        raise ValueError("The norm limit must be nonnegative.")

    # Avoid scaling numerical noise into a full position when forecasts match.
    if R == 0 or np.allclose(e, 0, atol=1e-12):
        return np.zeros_like(e, dtype=float)

    direction = spsolve(basis.M, e)
    return R * direction / basis.norm(direction)


def constrained_weights(basis, edge, unit_costs, max_quantity, max_loss, premiums=None, max_purchase=None, fee=0, spread=0):
    """Chapter 4 interface for callers that only need weights."""
    if premiums is None and (max_purchase is not None or spread):
        raise ValueError("Provide call midpoints for a purchase budget or spread.")
    prices = np.zeros(basis.B.shape[0]) if premiums is None else premiums
    market = MarketQuotes.simulated(prices, fee=fee, spread=spread)
    limits = TradingLimits(max_quantity, max_loss, max_purchase)
    problem = _call_problem(basis, market, limits, edge, unit_costs)
    solution, _, _ = solve(problem)
    return solution[:len(edge)]


def _call_problem(basis, market, limits, edge, unit_costs, covariance=None):
    """Chapter 4 example with a fixed call replication."""
    if min(limits.max_quantity, limits.max_loss, market.fee, market.spread) < 0 or (limits.max_purchase is not None and limits.max_purchase < 0):
        raise ValueError("Trading limits and costs must be nonnegative.")

    # Variables are payoff heights, calls bought and calls sold. Bw = buys - sales.
    n, m = basis.B.shape
    trades = hstack([basis.B, -eye(n), eye(n)])
    caps = market.calls.caps(market.quantity_step, limits.max_quantity)
    if np.allclose(edge, 0, atol=1e-12):
        caps = np.zeros_like(caps)
    lower = np.r_[np.full(m, -np.inf), np.zeros(2*n)]
    upper = np.r_[np.full(m, np.inf), caps]
    steps = np.r_[np.zeros(m), np.full(2*n, market.quantity_step)]

    # Add the fee and any half-spread to the reference cost.
    buy_charge, sell_charge = market.charges
    objective = np.r_[-np.asarray(edge), buy_charge, sell_charge]
    cost = np.r_[unit_costs, buy_charge, sell_charge]

    # Loss is entry cost minus height at each interior strike, and entry cost in the tails.
    losses = cost - np.eye(m, len(cost))
    A = np.vstack([losses, cost])
    b = np.full(m + 1, limits.max_loss)
    if limits.max_purchase is not None:
        purchases = np.r_[np.zeros(m), market.reference_prices + buy_charge, np.zeros(n)]
        A = np.vstack([A, purchases])
        b = np.r_[b, limits.max_purchase]

    return PortfolioProblem(objective, trades.tocsr(), A, b, lower, upper, steps, covariance, limits.max_std)
