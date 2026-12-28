"""Inspect efficient portfolios without changing the selected trades."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import csr_matrix

from portfolio.fem.execution import entry_costs
from portfolio.fem.expectation import payoff_variance
from portfolio.fem.optimisation import trading_solution


@st.cache_data(show_spinner="Calculating the efficient frontier…", max_entries=8, hash_funcs={csr_matrix: lambda matrix: matrix.toarray()})
def frontier_points(basis, g, mass_matrix, premiums, fee, spread, quantity, loss, budget, extra_risks):
    unit_costs = basis.B.T @ premiums

    def solve(cap):
        return trading_solution(basis, g - unit_costs, unit_costs, quantity, loss, premiums, budget, fee, spread, cap, mass_matrix)

    best, _ = solve(None)
    end = np.sqrt(payoff_variance(best, g, mass_matrix))
    # Include the exact risk levels of the comparison portfolios in the sampled curve.
    caps = np.unique(np.clip(np.r_[np.linspace(0, end, 21), extra_risks], 0, end))
    points = []
    for cap in caps:
        weights, multiplier = solve(cap) if cap < end else (best, 0)
        costs = entry_costs(basis.B @ weights, premiums, fee, spread)
        risk = np.sqrt(payoff_variance(weights, g, mass_matrix))
        slope = 2 * cap * multiplier if cap > 0 else None
        points.append((risk, weights @ g - costs.net, slope, weights, costs.net))
    return points


def plot_frontier(basis, weights, mode, g, mass_matrix, premiums, fee, spread):
    state = st.session_state
    quantity = state.get("fem_quantity", 2.0)
    loss = state.get("fem_loss", 1000.0)
    budget = state.get("fem_budget") if state.get("fem_limit_purchases") else None
    manual = state.fem_manual
    budget_label = "unlimited" if budget is None else f"{budget:,.2f}"
    st.caption(f"Trading limits · {quantity:g} calls per strike · maximum loss {loss:,.2f} · purchase budget {budget_label}. "
               "Only the P&L standard deviation limit varies. Edit limits under Optimal → Trading limits.")

    def risk(w):
        return np.sqrt(payoff_variance(w, g, mass_matrix))

    def violations(w):
        calls = basis.B @ w
        costs = entry_costs(calls, premiums, fee, spread)
        exceeded = []
        if max(abs(calls)) > quantity + 1e-7:
            exceeded.append("calls per strike")
        if costs.net - min(0, min(w)) > loss + 1e-6:
            exceeded.append("maximum loss")
        if budget is not None and costs.purchases > budget + 1e-6:
            exceeded.append("gross purchases")
        return exceeded

    try:
        points = frontier_points(basis, g, mass_matrix, premiums, fee, spread, quantity, loss, budget, (risk(manual), risk(weights)))
    except ValueError as error:
        st.warning(f"Could not calculate the frontier. {error}")
        return

    risks, profits, slopes, portfolios, costs = zip(*points)
    fig = go.Figure()
    fig.add_scatter(x=risks, y=profits, mode="lines+markers", name="Efficient frontier", line=dict(color="#0d9488"),
                    hovertemplate="Standard deviation %{x:,.2f}<br>Expected profit %{y:,.2f}<extra></extra>")
    fig.add_scatter(x=[risks[-1]], y=[profits[-1]], mode="markers", name="No risk cap",
                    marker=dict(symbol="diamond", size=16, color="#a478ed"))

    def marker(w, label, colour):
        profit = w @ g - entry_costs(basis.B @ w, premiums, fee, spread).net
        if violations(w):
            label += " (outside limits)"
        fig.add_scatter(x=[risk(w)], y=[profit], mode="markers", name=label, marker=dict(size=11, color=colour))
        return profit

    manual_profit = marker(manual, "Manual · current" if mode == "Manual" else "Manual", "#3284ef")
    if mode == "Optimal":
        marker(weights, "Current", "#e59328")

    if len(points) == 1:
        st.info("The best portfolio already has zero forecast risk. There is no trade-off to plot.")
        index = 0
    else:
        default = int(np.argmin(abs(np.array(risks) - risk(weights))))
        index = st.select_slider("Inspect a portfolio by P&L standard deviation", options=range(len(points)), value=default,
                                 format_func=lambda i: f"{risks[i]:,.2f}")
    fig.add_scatter(x=[risks[index]], y=[profits[index]], mode="markers", name="Inspecting",
                    marker=dict(symbol="circle-open", size=22, color="#e59328", line_width=2))
    fig.update_layout(xaxis_title="P&L standard deviation", yaxis_title="Expected profit after costs",
                      legend=dict(orientation="h", y=-0.25), margin=dict(t=15, b=40), height=440)
    st.plotly_chart(fig, width="stretch")

    exceeded = violations(manual)
    if not exceeded:
        match = np.argmin(abs(np.array(risks) - risk(manual)))
        st.caption(f"At the manual risk budget, the best expected profit is {profits[match]:,.2f}. "
                   f"Your manual portfolio earns {manual_profit:,.2f} in expectation, a gap of {profits[match] - manual_profit:,.2f}.")
    else:
        st.caption(f"The manual portfolio exceeds the limits for {', '.join(exceeded)}. Its expected profit is not directly comparable.")

    left, middle, right = st.columns(3)
    left.metric("Inspected risk", f"{risks[index]:,.2f}")
    middle.metric("Inspected expected profit", f"{profits[index]:,.2f}")
    slope = slopes[index]
    right.metric("Profit per extra $1 of risk", "—" if slope is None else f"${slope:.3f}",
                 help="Local change in optimal expected profit as you raise the risk limit. Beyond the uncapped optimum it is zero.")

    heights = np.r_[0, portfolios[index], 0]
    shape = go.Figure()
    shape.add_scatter(x=basis.strikes, y=heights - costs[index], name="P&L", line=dict(color="#3284ef"))
    shape.add_scatter(x=basis.strikes, y=heights, name="Gross payoff", line=dict(color="#0d9488", dash="dash"))
    shape.update_layout(xaxis_title="Price at expiry", yaxis_title="Inspected portfolio", height=330,
                        legend=dict(orientation="h"), margin=dict(t=10, b=35))
    st.plotly_chart(shape, width="stretch")
    st.caption("Outside the grid the payoff is zero and P&L equals minus entry cost. Inspecting a point leaves your selected trades unchanged.")
