"""Maximise expected profit under a payoff norm or trading limits."""

import clarabel
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack, vstack
from scipy.sparse.linalg import spsolve

from .execution import execution_charge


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
    """Return payoff heights and the shadow price of one extra unit of variance."""
    if max_std is not None and (max_std < 0 or mass_matrix is None):
        raise ValueError("A risk limit requires a nonnegative standard deviation and the weighted mass matrix.")
    if max_std == 0:
        return np.zeros_like(edge, dtype=float), None
    if min(max_quantity, max_loss, fee, spread) < 0 or (max_purchase is not None and max_purchase < 0):
        raise ValueError("Trading limits and costs must be nonnegative.")
    if premiums is None and (max_purchase is not None or spread):
        raise ValueError("Provide call midpoints for a purchase budget or spread.")
    if max_quantity == 0 or np.allclose(edge, 0, atol=1e-12):
        return np.zeros_like(edge, dtype=float), 0.0

    # Variables are payoff heights, calls bought and calls sold. Bw = buys - sales.
    n, m = basis.B.shape
    trades = hstack([basis.B, -eye(n), eye(n)])
    bounds = [(None, None)] * m + [(0, max_quantity)] * (2 * n)

    # Both sides pay the fee and half the spread relative to midpoint.
    mid = np.zeros(n) if premiums is None else np.asarray(premiums)
    charge = execution_charge(mid, fee, spread)
    objective = np.r_[-np.asarray(edge), charge, charge]
    cost = np.r_[unit_costs, charge, charge]

    # Loss is entry cost minus height at each interior strike, and entry cost in the tails.
    losses = cost - np.eye(m, len(cost))
    A = np.vstack([losses, cost])
    b = np.full(m + 1, max_loss)
    if max_purchase is not None:
        purchases = np.r_[np.zeros(m), mid + charge, np.zeros(n)]
        A = np.vstack([A, purchases])
        b = np.r_[b, max_purchase]

    result = linprog(objective, A_ub=A, b_ub=b, A_eq=trades, b_eq=np.zeros(n), bounds=bounds)
    if not result.success:
        raise ValueError(result.message)
    weights = result.x[:m]
    if max_std is None:
        return weights, 0.0

    # Keep the linear solution when the risk budget already covers it.
    g = np.asarray(edge) + unit_costs
    covariance = mass_matrix.toarray() - np.outer(g, g)
    if weights @ covariance @ weights <= max_std**2:
        return weights, 0.0

    return risk_limited_solution(objective, trades, A, b, max_quantity, covariance, max_std)


def risk_limited_solution(objective, trades, A, b, max_quantity, covariance, max_std):
    """Clarabel solves the same linear constraints plus ||R w|| <= max_std."""
    n = trades.shape[0]
    m = len(covariance)
    size = len(objective)

    # R.T @ R = covariance. Tiny negative eigenvalues can occur through roundoff.
    values, vectors = np.linalg.eigh(covariance)
    R = np.sqrt(np.maximum(values, 0))[:, None] * vectors.T

    # Clarabel expects explicit lower and upper bounds on purchases and sales.
    calls = eye(size, format="csc")[m:]
    limits = vstack([csc_matrix(A), -calls, calls])
    upper = np.r_[b, np.zeros(2 * n), np.full(2 * n, max_quantity)]

    # The last block puts (max_std, R @ weights) in a second-order cone.
    risk = np.zeros((m + 1, size))
    risk[1:, :m] = -R
    matrix = vstack([trades, limits, risk], format="csc")
    rhs = np.r_[np.zeros(n), upper, max_std, np.zeros(m)]
    cones = [clarabel.ZeroConeT(n), clarabel.NonnegativeConeT(len(upper)), clarabel.SecondOrderConeT(m + 1)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    result = clarabel.DefaultSolver(csc_matrix((size, size)), objective, matrix, rhs, cones, settings).solve()
    if result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
        raise ValueError(f"Risk optimisation failed ({result.status}).")

    # The cone multiplier prices one unit of standard deviation. V = max_std².
    multiplier = result.z[-m - 1] / (2 * max_std)
    return np.array(result.x[:m]), multiplier
