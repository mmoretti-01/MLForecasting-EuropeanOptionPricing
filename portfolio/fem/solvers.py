"""Numerical solvers for z = [payoff weights, purchases, sales]."""

from dataclasses import replace
from time import monotonic
from enum import Enum

import clarabel
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix, eye, hstack, vstack

from .constraints import PortfolioProblem


class SolverStatus(str, Enum):
    OPTIMAL = "Optimal"
    APPROXIMATE = "Approximately optimal"
    FEASIBLE = "Feasible, optimality unproven"


class SolverTimeout(ValueError):
    """No proven solution within the time budget."""

    def __init__(self, message, candidate=None):
        super().__init__(message)
        self.candidate = candidate


def one_side_per_option(problem):
    """A risk cap could reward fictitious fees on offsetting buys and sells."""
    m = len(problem.covariance)
    n = (len(problem.upper) - m) // 2
    buys, sales = np.split(problem.upper[m:], 2)
    active = np.flatnonzero((buys[:-1] > 0) & (sales[:-1] > 0))
    k = len(active)
    if not k:
        return problem
    if not np.isfinite(buys[active] + sales[active]).all():
        raise ValueError("Delivery fees with a risk limit require finite option sizes.")

    # A binary switch permits either buys <= ask_size * y or sales <= bid_size * (1-y).
    rows = np.arange(k)
    sides = np.zeros((2*k, len(problem.upper) + k))
    sides[rows, m + active] = sides[k + rows, m + n + active] = 1
    switches = len(problem.upper) + rows
    sides[rows, switches] = -buys[active]
    sides[k + rows, switches] = sales[active]
    zeros = np.zeros(k)
    replication = hstack([problem.replication, np.zeros((m, k))], format="csr")
    return replace(problem, objective=np.r_[problem.objective, zeros], replication=replication,
                   A=np.vstack([np.pad(problem.A, ((0, 0), (0, k))), sides]), b=np.r_[problem.b, zeros, sales[active]],
                   lower=np.r_[problem.lower, zeros], upper=np.r_[problem.upper, np.ones(k)], steps=np.r_[problem.steps, np.ones(k)])


def solve(problem: PortfolioProblem, time_limit=10):
    """Return trade variables, variance multiplier (when defined) and solver status."""
    if problem.max_std is not None and (problem.max_std < 0 or problem.covariance is None):
        raise ValueError("A risk limit requires a nonnegative cap and a covariance matrix.")
    if problem.delivery and problem.max_std is not None:
        problem = one_side_per_option(problem)
    if problem.steps.any():
        cuts = []
        if problem.max_std is not None:
            continuous = risk_solver(replace(problem, steps=np.zeros_like(problem.steps)))
            _seed_cut(continuous, problem.covariance, problem.max_std, cuts)
        return _linear_solution(problem, cuts, time_limit), None, SolverStatus.OPTIMAL
    if problem.max_std is not None:
        return risk_solver(problem)(problem.max_std)
    return _linear_solution(problem), 0.0, SolverStatus.OPTIMAL


def _risk_tangent(covariance, z):
    """A portfolio of risk R satisfies cut @ z <= R at every tangent."""
    m = len(covariance)
    gradient = covariance @ z[:m]
    risk = np.sqrt(max(0., z[:m] @ gradient))
    cut = np.zeros_like(z)
    if risk > 0:
        cut[:m] = gradient / risk
    return risk, cut


def _seed_cut(continuous, covariance, cap, cuts):
    """Start the lot search near the continuous risk boundary."""
    try:
        z, _, _ = continuous(cap)
    except ValueError:
        return  # Optional. The integer solver can generate its own cuts.
    risk, cut = _risk_tangent(covariance, z)
    if risk > 0:
        cuts.append(cut)


def _linear_solution(problem, cuts=None, time_limit=10):
    """Use lots for discrete trades and dollar-scaled units for continuous trades."""
    integer = problem.steps > 0
    # A tiny negative spot sale within solver tolerance can be material in dollars.
    continuous = (problem.lower == 0) & ~integer
    scale = np.where(integer, problem.steps, 1.)
    scale[continuous] = 1 / np.maximum(1., abs(problem.objective[continuous]))
    objective = problem.objective * scale
    replication = problem.replication.multiply(scale)
    rhs = np.zeros(replication.shape[0])
    A, b = problem.A * scale, problem.b
    if cuts is None:
        cuts = []
    if cuts:
        A = np.vstack([A, np.asarray(cuts) * scale])
        b = np.r_[b, np.full(len(cuts), problem.max_std)]
    bounds = np.column_stack([problem.lower / scale, problem.upper / scale])
    # Avoid losing a lot to floating-point division, e.g. 0.3 / 0.1.
    bounds[integer, 0] = np.ceil(bounds[integer, 0] - 1e-10)
    bounds[integer, 1] = np.floor(bounds[integer, 1] + 1e-10)

    # Get risk cuts quickly before spending the remaining time proving optimality.
    candidate = None
    quick = problem.max_std is not None
    deadline = monotonic() + time_limit
    while monotonic() < deadline:
        remaining = max(0.01, deadline - monotonic())
        options = {"time_limit": min(remaining, 0.6) if quick else remaining, "mip_rel_gap": 0.02 if quick else 0.}
        result = linprog(objective, A_ub=A, b_ub=b, A_eq=replication, b_eq=rhs,
                         bounds=bounds, integrality=integer, options=options if integer.any() else {})
        if result.status == 1 and result.x is None:
            if not quick:
                break
            quick = False
            continue
        if not result.success and result.status != 1:
            raise ValueError(result.message)
        z = scale * result.x
        if problem.max_std is not None:
            risk, cut = _risk_tangent(problem.covariance, z)
            if risk > problem.max_std + 1e-6:
                cuts.append(cut)
                A = np.vstack([A, cut * scale])
                b = np.r_[b, problem.max_std]
                continue
        if result.success and (not quick or getattr(result, "mip_gap", None) == 0):
            return z
        if candidate is None or problem.objective @ z < problem.objective @ candidate:
            candidate = z
        quick = False

    raise SolverTimeout("Lot-size optimisation reached its time limit.", candidate)


def lot_frontier_solver(problem):
    """Reuse valid risk tangents across caps. Only their right-hand side changes."""
    if problem.delivery:
        problem = one_side_per_option(problem)
    cuts = []
    continuous = risk_solver(replace(problem, steps=np.zeros_like(problem.steps)))
    deadline = monotonic() + 30  # Bound the whole sweep even when 21 samples are requested.

    def solve_cap(cap):
        if monotonic() >= deadline:
            raise SolverTimeout("Frontier time limit reached.")
        _seed_cut(continuous, problem.covariance, cap, cuts)
        remaining = min(10, deadline - monotonic())
        return _linear_solution(replace(problem, max_std=cap), cuts, remaining), None, SolverStatus.OPTIMAL

    return solve_cap


def risk_solver(problem):
    """Prepare one continuous cone problem for all risk caps along a frontier."""
    if problem.steps.any():
        raise ValueError("Use solve() for discrete option lots.")
    covariance = problem.covariance
    m = len(covariance)
    size = len(problem.objective)
    equalities = problem.replication.shape[0]

    # Only finite bounds become rows. Weights can be signed and spot can be uncapped.
    identity = eye(size, format="csr")
    lower = np.isfinite(problem.lower)
    upper = np.isfinite(problem.upper)
    limits = vstack([problem.A, -identity[lower], identity[upper]])
    bounds = np.r_[problem.b, -problem.lower[lower], problem.upper[upper]]

    # R.T @ R = covariance, including the zero eigenvalue of a constant payoff.
    values, vectors = np.linalg.eigh(covariance)
    R = np.sqrt(np.maximum(values, 0))[:, None] * vectors.T
    risk = np.zeros((m + 1, size))
    risk[1:, :m] = -R
    matrix = vstack([problem.replication, limits, risk], format="csc")
    cones = [clarabel.ZeroConeT(equalities), clarabel.NonnegativeConeT(len(bounds)), clarabel.SecondOrderConeT(m + 1)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False

    def solve_cap(max_std):
        rhs = np.r_[np.zeros(equalities), bounds, max_std, np.zeros(m)]
        result = clarabel.DefaultSolver(csc_matrix((size, size)), problem.objective, matrix, rhs, cones, settings).solve()
        if result.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
            raise ValueError(f"Risk optimisation failed ({result.status}).")

        # Convert the multiplier for standard deviation to one for variance.
        multiplier = result.z[-m-1] / (2 * max_std) if max_std > 0 else None
        status = SolverStatus.OPTIMAL if result.status == clarabel.SolverStatus.Solved else SolverStatus.APPROXIMATE
        return np.asarray(result.x), multiplier, status

    return solve_cap
