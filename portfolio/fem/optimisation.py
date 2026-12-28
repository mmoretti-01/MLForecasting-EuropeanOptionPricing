"""Maximise expected profit under a payoff norm or trading limits."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye, hstack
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
    """Maximise profit after a fee per call and a full spread expressed as a fraction of midpoint."""
    if min(max_quantity, max_loss, fee, spread) < 0 or (max_purchase is not None and max_purchase < 0):
        raise ValueError("Trading limits and costs must be nonnegative.")
    if premiums is None and (max_purchase is not None or spread):
        raise ValueError("Provide call midpoints for a purchase budget or spread.")
    if max_quantity == 0 or np.allclose(edge, 0, atol=1e-12):
        return np.zeros_like(edge, dtype=float)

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
    return result.x[:m]
