"""Inspect efficient portfolios without changing the selected trades."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import csr_matrix

from portfolio.fem import efficient_frontier, evaluate


frontier_points = st.cache_data(efficient_frontier, show_spinner="Calculating the efficient frontier…",
                                max_entries=8, hash_funcs={csr_matrix: lambda matrix: matrix.toarray()})


def plot_frontier(basis, market, moments, limits, current, mode):
    try:
        manual = evaluate(basis, market, moments, st.session_state.fem_manual)
    except ValueError:
        manual = None
    if mode == "Optimal" and manual and not np.any(manual.quantities):
        manual = None
    budget = limits.max_purchase
    budget_label = "unlimited" if budget is None else f"{budget:,.2f}"
    sizes = "displayed bid and ask sizes" if market.strikes is not None else f"{limits.max_quantity:g} calls per strike"
    st.caption(f"Trading limits · {sizes} · maximum loss {limits.max_loss:,.2f} · purchase budget {budget_label}. "
               "Only the P&L standard deviation limit varies. Edit limits under Optimal → Trading limits.")

    samples = 7
    if market.quantity_step:
        samples = st.selectbox("Risk budgets to sample", [7, 13, 21], help="More budgets can reveal other portfolios but take longer to optimise.")

    def violations(result):
        exceeded = []
        if not market.valid_quantities(result.quantities):
            exceeded.append("call increment")
        if market.strikes is None and max(abs(result.quantities)) > limits.max_quantity + 1e-7:
            exceeded.append("calls per strike")
        if result.max_loss > limits.max_loss + 1e-6:
            exceeded.append("maximum loss")
        if budget is not None and result.costs.purchases > budget + 1e-6:
            exceeded.append("gross purchases")
        return exceeded

    try:
        extra_risks = (manual.standard_deviation, current.standard_deviation) if manual else (current.standard_deviation,)
        points = frontier_points(basis, market, moments, limits, extra_risks, samples)
    except ValueError as error:
        st.warning(f"Could not calculate the frontier. {error}")
        return

    risks = np.array([point.standard_deviation for point in points])
    profits = np.array([point.expected_profit for point in points])
    fig = go.Figure()
    if market.quantity_step:
        st.caption(f"{len(points)} distinct portfolios · {market.quantity_step:g} calls per step. Dots show attainable portfolios. "
                   "Straight lines connect the sampled portfolios as a visual guide.")
    fig.add_scatter(x=risks, y=profits, mode="lines+markers", name="Sampled frontier" if market.quantity_step else "Efficient frontier",
                    line=dict(color="#0d9488", shape="linear", width=2),
                    marker=dict(size=9, color="#0d9488"),
                    hovertemplate="Standard deviation %{x:,.2f}<br>Expected profit %{y:,.2f}<extra></extra>")
    fig.add_scatter(x=[risks[-1]], y=[profits[-1]], mode="markers", name="No risk cap",
                    marker=dict(symbol="diamond", size=16, color="#a478ed"))

    def marker(result, label, colour):
        if violations(result):
            label += " (outside limits)"
        fig.add_scatter(x=[result.standard_deviation], y=[result.expected_profit], mode="markers", name=label, marker=dict(size=11, color=colour))

    if manual:
        marker(manual, "Manual · current" if mode == "Manual" else "Manual", "#3284ef")
    if mode == "Optimal":
        marker(current, "Current", "#e59328")

    if len(points) == 1:
        st.info("Only one distinct portfolio was found at these risk budgets.")
        index = 0
    else:
        default = int(np.argmin(abs(risks - current.standard_deviation)))
        if market.quantity_step:
            index = st.selectbox("Inspect a sampled portfolio", range(len(points)), index=default,
                                 format_func=lambda i: f"Risk {risks[i]:,.2f} · Expected profit {profits[i]:,.2f}")
        else:
            index = st.select_slider("Inspect a portfolio by P&L standard deviation", options=range(len(points)), value=default,
                                     format_func=lambda i: f"{risks[i]:,.2f}")
    fig.add_scatter(x=[risks[index]], y=[profits[index]], mode="markers", name="Inspecting",
                    marker=dict(symbol="circle-open", size=28, color="#64748b", line_width=2))
    fig.update_layout(xaxis_title="P&L standard deviation", yaxis_title="Expected profit after costs",
                      legend=dict(orientation="h", y=-0.25), margin=dict(t=45, b=50), height=460)
    st.plotly_chart(fig, width="stretch")

    if manual:
        exceeded = violations(manual)
        if not exceeded:
            match = np.flatnonzero(risks <= manual.standard_deviation + 1e-6)[-1] if market.quantity_step else np.argmin(abs(risks - manual.standard_deviation))
            st.caption(f"At the manual risk budget, the best expected profit is {profits[match]:,.2f}. "
                       f"Your manual portfolio earns {manual.expected_profit:,.2f} in expectation, a gap of {profits[match] - manual.expected_profit:,.2f}.")
        else:
            st.caption(f"The manual portfolio exceeds the limits for {', '.join(exceeded)}. Its expected profit is not directly comparable.")

    left, middle, right = st.columns(3)
    left.metric("Inspected risk", f"{risks[index]:,.2f}")
    middle.metric("Inspected expected profit", f"{profits[index]:,.2f}")
    selected = points[index]
    if market.quantity_step:
        right.metric("Inspected maximum loss", f"{selected.max_loss:,.2f}")
    else:
        slope = 2 * selected.standard_deviation * selected.multiplier if selected.multiplier is not None else None
        right.metric("Profit per extra $1 of risk", "—" if slope is None else f"${slope:.3f}",
                     help="Local change in optimal expected profit as you raise the risk limit. Beyond the uncapped optimum it is zero.")

    heights = np.r_[0, selected.weights, 0]
    shape = go.Figure()
    shape.add_scatter(x=basis.strikes, y=heights - selected.costs.net, name="P&L", line=dict(color="#3284ef"))
    shape.add_scatter(x=basis.strikes, y=heights, name="Gross payoff", line=dict(color="#0d9488", dash="dash"))
    shape.update_layout(xaxis_title="Price at expiry", yaxis_title="Inspected portfolio", height=330,
                        legend=dict(orientation="h"), margin=dict(t=10, b=35))
    st.plotly_chart(shape, width="stretch")
    st.caption("Outside the grid the payoff is zero and P&L equals minus entry cost. Inspecting a point leaves your selected trades unchanged.")
