"""Maximise expected profit under a payoff norm or trading limits."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import eye, hstack
from scipy.sparse.linalg import spsolve

from .constraints import PortfolioProblem, TradingLimits
from .solvers import risk_solver, solve
from .execution import EntryCosts, MarketQuotes
from .expectation import ForecastMoments


@dataclass(frozen=True)
class OptimisationResult:
    weights: np.ndarray
    quantities: np.ndarray
    costs: EntryCosts
    expected_payoff: float
    standard_deviation: float
    multiplier: float | None = None

    @property
    def expected_profit(self):
        return self.expected_payoff - self.costs.net

    @property
    def max_loss(self):
        return max(0, self.costs.net - min(0, self.weights.min()))

    @property
    def max_profit(self):
        return max(0, self.weights.max()) - self.costs.net


def evaluate(basis, market, forecast, weights, multiplier=None):
    """Use the same costs and risk measures for manual and optimised portfolios."""
    weights = np.asarray(weights)
    market.check_grid(basis)
    forecast = forecast.interior(basis)
    quantities = basis.B @ weights
    # Solver roundoff at a zero bound must not trigger a trade on a missing quote.
    if market.strikes is not None:
        quantities[np.abs(quantities) < 1e-7] = 0
    costs = market.costs(quantities)
    return OptimisationResult(weights, quantities, costs, weights @ forecast.g, forecast.standard_deviation(weights), multiplier)


def optimise(basis, market: MarketQuotes, forecast: ForecastMoments, limits: TradingLimits) -> OptimisationResult:
    market.check_grid(basis)
    forecast = forecast.interior(basis)
    unit_costs = basis.B.T @ market.reference_prices
    edge = forecast.g - unit_costs
    covariance = forecast.covariance if limits.max_std is not None else None
    problem = _call_problem(basis, market, limits, edge, unit_costs, covariance)
    if limits.max_std == 0 or not problem.upper[len(edge):].any():
        return evaluate(basis, market, forecast, np.zeros_like(edge))
    solution, multiplier = solve(problem)
    weights = solution[:len(edge)]
    return evaluate(basis, market, forecast, weights, multiplier)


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
    solution, _ = solve(problem)
    return solution[:len(edge)]


def _call_problem(basis, market, limits, edge, unit_costs, covariance=None):
    """Bridge the current call-only interface to the general solver until Step 5.6."""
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


def efficient_frontier(basis, market, forecast, limits, extra_risks=(), samples=7):
    """Vary only the risk budget, including the comparison portfolios' risk levels."""
    market.check_grid(basis)
    forecast = forecast.interior(basis)
    unit_costs = basis.B.T @ market.reference_prices
    edge = forecast.g - unit_costs
    problem = _call_problem(basis, market, replace(limits, max_std=None), edge, unit_costs, forecast.covariance)
    solution, _ = solve(problem)
    weights = solution[:len(edge)]
    best = evaluate(basis, market, forecast, weights, None if market.quantity_step else 0.0)
    end = best.standard_deviation
    if end == 0:
        return [best]

    if market.quantity_step:
        caps = np.unique(np.clip(np.r_[np.linspace(0, end, samples), extra_risks], 0, end))
        candidates = [evaluate(basis, market, forecast, np.zeros_like(weights)), best]
        for cap in caps[1:-1]:
            solution, _ = solve(replace(problem, max_std=cap))
            candidates.append(evaluate(basis, market, forecast, solution[:len(edge)]))

        # Different caps can yield the same portfolio. Keep the lowest risk for each profit.
        points = []
        for point in sorted(candidates, key=lambda p: (p.standard_deviation, -p.expected_profit)):
            if not points or point.expected_profit > points[-1].expected_profit + 1e-8:
                points.append(point)
        return points

    caps = np.unique(np.clip(np.r_[np.linspace(0, end, 21), extra_risks], 0, end))
    solve_cap = risk_solver(problem)
    points = [evaluate(basis, market, forecast, np.zeros_like(weights))]
    for cap in caps[1:-1]:
        solution, multiplier = solve_cap(cap)
        points.append(evaluate(basis, market, forecast, solution[:len(edge)], multiplier))
    return points + [best]
