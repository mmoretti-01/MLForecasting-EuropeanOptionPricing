"""Joint optimisation of expiry payoffs and their replication."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import eye, hstack
from scipy.sparse.linalg import spsolve

from ..risk import ProfitProfile
from .constraints import PortfolioProblem, TradingLimits, build_problem
from .execution import EntryCosts, MarketQuotes
from .expectation import ForecastMoments
from .solvers import SolverTimeout, lot_frontier_solver, risk_solver, solve


@dataclass(frozen=True)
class OptimisationResult:
    weights: np.ndarray
    calls: np.ndarray
    puts: np.ndarray
    spot: float
    costs: EntryCosts
    profile: ProfitProfile
    expected_payoff: float
    standard_deviation: float
    multiplier: float | None = None
    optimal: bool = True

    @property
    def quantities(self):
        return np.r_[self.calls, self.puts, self.spot]

    @property
    def expected_profit(self):
        return self.expected_payoff - self.costs.net

    @property
    def max_loss(self):
        return np.inf if self.profile.final_slope < 0 else max(0., -self.profile.profits.min())

    @property
    def max_profit(self):
        return np.inf if self.profile.final_slope > 0 else self.profile.profits.max()


def evaluate(basis, market, forecast, quantities, multiplier=None):
    """Value the actual signed trades. Several portfolios can have the same weights."""
    calls, puts = np.split(quantities[:-1], 2)
    costs = market.costs(quantities)
    weights = basis.A @ quantities
    if abs(weights[-1]) < 1e-10:
        weights[-1] = 0.
    profile = basis.profit_profile(weights, costs.net)
    return OptimisationResult(weights, calls, puts, quantities[-1], costs, profile, weights @ forecast.g,
                              forecast.standard_deviation(weights), multiplier)


def _portfolio(basis, market, forecast, limits, solution, multiplier):
    """Remove solver roundoff, then check the portfolio in actual trading units."""
    purchases, sales = np.split(solution[basis.dimension:], 2)
    q = purchases - sales
    if market.quantity_step:
        q[:-1] = np.rint(q[:-1] / market.quantity_step) * market.quantity_step
    q[abs(q) < 1e-10] = 0.
    result = evaluate(basis, market, forecast, q, multiplier)
    if result.expected_profit <= 1e-7:
        return evaluate(basis, market, forecast, np.zeros_like(q))
    if result.max_loss > limits.max_loss + 1e-4:
        raise ValueError("The solved trades exceed the maximum loss.")
    if limits.max_purchase is not None and result.costs.budget_used > limits.max_purchase + 1e-4:
        raise ValueError("The solved trades exceed the capital budget.")
    if limits.max_std is not None and result.standard_deviation > limits.max_std + 1e-4:
        raise ValueError("The solved trades exceed the risk limit.")
    return result


def optimise(basis, market: MarketQuotes, forecast: ForecastMoments, limits: TradingLimits, *,
             time_limit=10, allow_partial=False) -> OptimisationResult:
    problem = build_problem(basis, market, forecast, limits)
    if limits.max_std == 0:
        return evaluate(basis, market, forecast, np.zeros(basis.A.shape[1]))
    try:
        solution, multiplier = solve(problem, time_limit)
    except SolverTimeout as error:
        if not allow_partial or error.candidate is None:
            raise
        partial = _portfolio(basis, market, forecast, limits, error.candidate, None)
        # Verify actual trades after rounding, netting and recomputing the payoff.
        q = partial.quantities
        z = np.r_[partial.weights, np.maximum(q, 0), np.maximum(-q, 0)]
        if not np.isfinite(z).all() or np.any(z > problem.upper + 1e-8) or np.any(problem.A @ z > problem.b + 1e-6):
            raise
        return replace(partial, optimal=False)
    return _portfolio(basis, market, forecast, limits, solution, multiplier)


def efficient_frontier(basis, market, forecast, limits, extra_risks=(), samples=7):
    points, _ = frontier_samples(basis, market, forecast, limits, extra_risks, samples)
    return points


def frontier_samples(basis, market, forecast, limits, extra_risks=(), samples=7, current=None):
    """Return verified portfolios and any risk caps that timed out."""
    best = current if limits.max_std is None and current is not None and current.optimal else None
    skipped = []
    limits = replace(limits, max_std=None)
    problem = build_problem(basis, market, forecast, limits)
    if best is None:
        try:
            solution, multiplier = solve(problem)
            best = _portfolio(basis, market, forecast, limits, solution, multiplier)
        except SolverTimeout:
            if current is None:
                raise
            best = current
            skipped.append(np.inf)
    end = best.standard_deviation
    if end == 0:
        return [best], skipped

    idle = evaluate(basis, market, forecast, np.zeros(basis.A.shape[1]))
    points = [best]
    if market.quantity_step:
        solve_cap = lot_frontier_solver(problem)
    else:
        samples = 21
        solve_cap = risk_solver(problem)

    caps = np.unique(np.clip(np.r_[np.linspace(0, end, samples), extra_risks], 0, end))
    # Start with the looser, usually faster caps so tighter solves inherit their cuts.
    for cap in caps[-2:0:-1]:
        if cap >= points[-1].standard_deviation:
            continue
        try:
            solution, multiplier = solve_cap(cap)
        except SolverTimeout:
            skipped.append(cap)
            continue
        point = _portfolio(basis, market, forecast, replace(limits, max_std=cap), solution, multiplier)
        if point.expected_profit > 1e-7 and point.expected_profit < points[-1].expected_profit - 1e-7:
            points.append(point)
    return [idle, *reversed(points)], sorted(skipped)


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
