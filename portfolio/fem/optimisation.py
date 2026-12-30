"""Joint optimisation of expiry payoffs and their replication."""

from dataclasses import dataclass, replace

import numpy as np

from ..risk import ProfitProfile
from .constraints import TradingLimits, build_problem
from .execution import EntryCosts, MarketQuotes
from .expectation import ForecastMoments
from .solvers import SolverStatus, SolverTimeout, lot_frontier_solver, risk_solver, solve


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
    status: SolverStatus = SolverStatus.FEASIBLE

    @property
    def optimal(self):
        return self.status == SolverStatus.OPTIMAL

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
    market.check_grid(basis)
    calls, puts = np.split(quantities[:-1], 2)
    costs = market.costs(quantities)
    weights = basis.A @ quantities - basis.fees @ np.abs(quantities)
    if abs(weights[-1]) < 1e-10:
        weights[-1] = 0.
    profile = basis.profit_profile(weights, costs.net)
    return OptimisationResult(weights, calls, puts, quantities[-1], costs, profile, weights @ forecast.g,
                              forecast.standard_deviation(weights), multiplier)


def _portfolio(basis, market, forecast, limits, solution, multiplier):
    """Remove solver roundoff, then check the portfolio in actual trading units."""
    # Ignore any auxiliary side switches after the two trade blocks.
    n = basis.A.shape[1]
    purchases, sales = np.split(solution[basis.dimension:basis.dimension + 2*n], 2)
    q = purchases - sales
    if market.quantity_step:
        q[:-1] = np.rint(q[:-1] / market.quantity_step) * market.quantity_step
    q[abs(q) < 1e-10] = 0.
    result = evaluate(basis, market, forecast, q, multiplier)
    if not np.isfinite([result.expected_profit, result.standard_deviation, *result.quantities]).all():
        raise ValueError("The solver returned a non-finite portfolio.")
    if limits.max_spot is not None and abs(result.spot) > limits.max_spot + 1e-8:
        raise ValueError("The solved trades exceed the spot limit.")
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
    try:
        solution, multiplier, status = solve(problem, time_limit)
    except SolverTimeout as error:
        if not allow_partial or error.candidate is None:
            raise
        partial = _portfolio(basis, market, forecast, limits, error.candidate, None)
        # Verify actual trades after rounding, netting and recomputing the payoff.
        q = partial.quantities
        z = np.r_[partial.weights, np.maximum(q, 0), np.maximum(-q, 0)]
        if not np.isfinite(z).all() or np.any(z > problem.upper + 1e-8) or np.any(problem.A @ z > problem.b + 1e-6):
            raise
        return partial
    return replace(_portfolio(basis, market, forecast, limits, solution, multiplier), status=status)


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
            solution, multiplier, status = solve(problem)
            best = replace(_portfolio(basis, market, forecast, limits, solution, multiplier), status=status)
        except SolverTimeout:
            if current is None:
                raise
            best = current
            skipped.append(np.inf)
    end = best.standard_deviation
    if end == 0:
        return [best], skipped

    points = [best]
    if market.quantity_step or basis.delivery:
        solve_cap = lot_frontier_solver(problem)
    else:
        samples = 21
        solve_cap = risk_solver(problem)

    caps = np.unique(np.clip(np.r_[np.linspace(0, end, samples), extra_risks], 0, end))
    # Start with the looser, usually faster caps so tighter solves inherit their cuts.
    for cap in caps[-2::-1]:
        if cap >= points[-1].standard_deviation:
            continue
        try:
            solution, multiplier, status = solve_cap(cap)
        except SolverTimeout:
            skipped.append(cap)
            continue
        point = _portfolio(basis, market, forecast, replace(limits, max_std=cap), solution, multiplier)
        point = replace(point, status=status)
        if point.expected_profit < points[-1].expected_profit - 1e-7:
            points.append(point)
        elif point.standard_deviation < points[-1].standard_deviation:
            points[-1] = point
    return list(reversed(points)), sorted(skipped)
