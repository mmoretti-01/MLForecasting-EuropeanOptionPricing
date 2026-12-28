"""Maximise expected profit under a payoff norm or trading limits."""

from dataclasses import dataclass
from time import monotonic

import clarabel
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack, vstack
from scipy.sparse.linalg import spsolve

from .execution import EntryCosts, MarketQuotes
from .expectation import ForecastMoments


@dataclass(frozen=True)
class TradingLimits:
    max_quantity: float
    max_loss: float
    max_purchase: float | None = None
    max_std: float | None = None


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
    quantities = basis.B @ weights
    # Solver roundoff at a zero bound must not trigger a trade on a missing quote.
    if market.strikes is not None:
        quantities[np.abs(quantities) < 1e-7] = 0
    costs = market.costs(quantities)
    return OptimisationResult(weights, quantities, costs, weights @ forecast.g, forecast.standard_deviation(weights), multiplier)


def optimise(basis, market: MarketQuotes, forecast: ForecastMoments, limits: TradingLimits) -> OptimisationResult:
    market.check_grid(basis)
    unit_costs = basis.B.T @ market.reference_prices
    edge = forecast.g - unit_costs
    weights, multiplier = _solve(basis, market, forecast, limits, edge, unit_costs)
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
    weights, _ = trading_solution(basis, edge, unit_costs, max_quantity, max_loss, premiums, max_purchase, fee, spread)
    return weights


def trading_solution(basis, edge, unit_costs, max_quantity, max_loss, premiums=None, max_purchase=None,
                     fee=0, spread=0, max_std=None, mass_matrix=None):
    """Compatibility for callers supplying precomputed midpoint edges and costs."""
    if premiums is None and (max_purchase is not None or spread):
        raise ValueError("Provide call midpoints for a purchase budget or spread.")
    market = MarketQuotes(np.zeros(basis.B.shape[0]) if premiums is None else np.asarray(premiums), fee, spread)
    limits = TradingLimits(max_quantity, max_loss, max_purchase, max_std)
    forecast = ForecastMoments(np.asarray(edge) + unit_costs, mass_matrix)
    return _solve(basis, market, forecast, limits, edge, unit_costs)


def _solve(basis, market, forecast, limits, edge, unit_costs):
    max_std = limits.max_std
    if max_std is not None and (max_std < 0 or forecast.mass_matrix is None):
        raise ValueError("A risk limit requires a nonnegative standard deviation and the weighted mass matrix.")
    if max_std == 0:
        return np.zeros_like(edge, dtype=float), None
    weights, problem = _linear_solution(basis, market, limits, edge, unit_costs)
    if market.quantity_step:
        if max_std is not None and problem is not None:
            weights = _lot_solution(*problem, market.quantity_step, forecast.covariance, max_std, weights)
        return weights, None
    if max_std is None or problem is None:
        return weights, 0.0
    covariance = forecast.covariance
    if weights @ covariance @ weights <= max_std**2:
        return weights, 0.0
    solve = _risk_solver(*problem, covariance)
    return solve(max_std)


def _linear_solution(basis, market, limits, edge, unit_costs):
    """Solve without a risk cap and keep the constraints for tighter budgets."""
    if min(limits.max_quantity, limits.max_loss, market.fee, market.spread) < 0 or (limits.max_purchase is not None and limits.max_purchase < 0):
        raise ValueError("Trading limits and costs must be nonnegative.")
    if limits.max_quantity == 0 or np.allclose(edge, 0, atol=1e-12):
        return np.zeros_like(edge, dtype=float), None

    # Variables are payoff heights, calls bought and calls sold. Bw = buys - sales.
    n, m = basis.B.shape
    trades = hstack([basis.B, -eye(n), eye(n)])
    caps = market.quantity_caps(limits.max_quantity)
    bounds = [(None, None)] * m + [(0, cap) for cap in caps]

    # Add the fee and any half-spread to the reference cost.
    charge = market.charge
    objective = np.r_[-np.asarray(edge), charge, charge]
    cost = np.r_[unit_costs, charge, charge]

    # Loss is entry cost minus height at each interior strike, and entry cost in the tails.
    losses = cost - np.eye(m, len(cost))
    A = np.vstack([losses, cost])
    b = np.full(m + 1, limits.max_loss)
    if limits.max_purchase is not None:
        purchases = np.r_[np.zeros(m), market.reference_prices + charge, np.zeros(n)]
        A = np.vstack([A, purchases])
        b = np.r_[b, limits.max_purchase]

    problem = (objective, trades, A, b, caps)
    if market.quantity_step:
        return _lot_solution(*problem, market.quantity_step), problem

    result = linprog(objective, A_ub=A, b_ub=b, A_eq=trades, b_eq=np.zeros(n), bounds=bounds)
    if not result.success:
        raise ValueError(result.message)
    return result.x[:m], problem


def _lot_solution(objective, trades, A, b, caps, step, covariance=None, max_std=None, weights=None):
    """Measure purchases and sales in whole lots. Heights scale by the same step."""
    n = trades.shape[0]
    m = len(objective) - 2 * n
    bounds = [(None, None)] * m + [(0, round(cap / step)) for cap in caps]
    integer = np.r_[np.zeros(m), np.ones(2 * n)]
    deadline = monotonic() + 10

    while monotonic() < deadline:
        if weights is not None:
            # A tangent to the risk constraint rules out this infeasible portfolio.
            risk = np.sqrt(max(0, weights @ covariance @ weights))
            if risk <= max_std + 1e-6:
                return weights
            gradient = covariance @ weights / risk
            A = np.vstack([A, np.r_[gradient, np.zeros(2 * n)]])
            b = np.r_[b, max_std]

        result = linprog(objective, A_ub=A, b_ub=b / step, A_eq=trades, b_eq=np.zeros(n),
                         bounds=bounds, integrality=integer, options={"time_limit": max(0.01, deadline - monotonic()), "mip_rel_gap": 0.0})
        if not result.success:
            raise ValueError(result.message)
        weights = result.x[:m] * step
        if max_std is None:
            return weights
    raise ValueError("The lot-size optimisation timed out. Try a smaller position limit.")


def _risk_solver(objective, trades, A, b, caps, covariance):
    """Prepare the common matrix once. Only the risk cap changes along the frontier."""
    n = trades.shape[0]
    m = len(covariance)
    size = len(objective)

    # R.T @ R = covariance. Tiny negative eigenvalues can occur through roundoff.
    values, vectors = np.linalg.eigh(covariance)
    R = np.sqrt(np.maximum(values, 0))[:, None] * vectors.T

    # Clarabel expects explicit lower and upper bounds on purchases and sales.
    calls = eye(size, format="csc")[m:]
    limits = vstack([csc_matrix(A), -calls, calls])
    upper = np.r_[b, np.zeros(2 * n), caps]

    # The last block puts (max_std, R @ weights) in a second-order cone.
    risk = np.zeros((m + 1, size))
    risk[1:, :m] = -R
    matrix = vstack([trades, limits, risk], format="csc")
    cones = [clarabel.ZeroConeT(n), clarabel.NonnegativeConeT(len(upper)), clarabel.SecondOrderConeT(m + 1)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    def solve(max_std):
        rhs = np.r_[np.zeros(n), upper, max_std, np.zeros(m)]
        result = clarabel.DefaultSolver(csc_matrix((size, size)), objective, matrix, rhs, cones, settings).solve()
        if result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
            raise ValueError(f"Risk optimisation failed ({result.status}).")

        # The cone multiplier prices one unit of standard deviation. V = max_std².
        multiplier = result.z[-m - 1] / (2 * max_std)
        return np.array(result.x[:m]), multiplier

    return solve


def efficient_frontier(basis, market, forecast, limits, extra_risks=(), samples=7):
    """Vary only the risk budget, including the comparison portfolios' risk levels."""
    market.check_grid(basis)
    unit_costs = basis.B.T @ market.reference_prices
    edge = forecast.g - unit_costs
    weights, problem = _linear_solution(basis, market, limits, edge, unit_costs)
    best = evaluate(basis, market, forecast, weights, None if market.quantity_step else 0.0)
    end = best.standard_deviation
    if end == 0:
        return [best]

    if market.quantity_step:
        caps = np.unique(np.clip(np.r_[np.linspace(0, end, samples), extra_risks], 0, end))
        candidates = [evaluate(basis, market, forecast, np.zeros_like(weights)), best]
        covariance = forecast.covariance
        for cap in caps[1:-1]:
            w = _lot_solution(*problem, market.quantity_step, covariance, cap, weights)
            candidates.append(evaluate(basis, market, forecast, w))

        # Different caps can yield the same portfolio. Keep the lowest risk for each profit.
        points = []
        for point in sorted(candidates, key=lambda p: (p.standard_deviation, -p.expected_profit)):
            if not points or point.expected_profit > points[-1].expected_profit + 1e-8:
                points.append(point)
        return points

    caps = np.unique(np.clip(np.r_[np.linspace(0, end, 21), extra_risks], 0, end))
    solve = _risk_solver(*problem, forecast.covariance)
    points = [evaluate(basis, market, forecast, np.zeros_like(weights))]
    for cap in caps[1:-1]:
        weights, multiplier = solve(cap)
        points.append(evaluate(basis, market, forecast, weights, multiplier))
    return points + [best]
