"""Inspect efficient portfolios without changing the selected trades."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import csr_matrix

from portfolio.fem.optimisation import frontier_samples


frontier_points = st.cache_data(frontier_samples, show_spinner="Calculating the efficient frontier…",
                                max_entries=8, hash_funcs={csr_matrix: lambda matrix: matrix.toarray()})


def plot_frontier(basis, market, moments, limits, current):
    budget = limits.max_purchase
    budget_label = "unlimited" if budget is None else f"{budget:,.2f}"
    sizes = "displayed bid and ask sizes" if market.strikes is not None else f"{limits.max_quantity:g} options per strike and type"
    st.caption(f"Trading limits · {sizes} · maximum loss {limits.max_loss:,.2f} · capital budget {budget_label}. "
               "Only the P&L standard deviation limit varies. Edit limits under Portfolio construction.")

    samples = 7
    if market.quantity_step:
        samples = st.selectbox("Risk budgets to sample", [7, 13, 21], help="More budgets can reveal other portfolios but take longer to optimise.")

    try:
        points, skipped = frontier_points(basis, market, moments, limits, (current.standard_deviation,), samples, current)
    except ValueError as error:
        st.warning(f"Could not calculate the frontier. {error}")
        return

    if skipped:
        missing = ", ".join("uncapped" if np.isinf(cap) else f"{cap:,.2f}" for cap in skipped)
        st.warning(f"Partial frontier. The solver reached its time limit. Unfinished risk budgets include {missing}. "
                   "Inspect each point for solver status.")

    risks = np.array([point.standard_deviation for point in points])
    profits = np.array([point.expected_profit for point in points])
    fig = go.Figure()
    if market.quantity_step:
        st.caption(f"{len(points)} distinct portfolios · {market.quantity_step:g} options per step. Dots show attainable portfolios. "
                   "Straight lines connect the sampled portfolios as a visual guide.")
    fig.add_scatter(x=risks, y=profits, mode="lines+markers", name="Sampled frontier" if market.quantity_step else "Efficient frontier",
                    line=dict(color="#0d9488", shape="linear", width=2),
                    marker=dict(size=9, color="#0d9488"), text=[p.status.value for p in points],
                    hovertemplate="%{text}<br>Standard deviation %{x:,.2f}<br>Expected profit %{y:,.2f}<extra></extra>")
    if np.inf not in skipped and points[-1].optimal:
        fig.add_scatter(x=[risks[-1]], y=[profits[-1]], mode="markers", name="No risk cap",
                        marker=dict(symbol="diamond", size=16, color="#a478ed"))

    fig.add_scatter(x=[current.standard_deviation], y=[current.expected_profit], name="Current", mode="markers",
                    marker=dict(size=11, color="#e59328"))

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

    left, middle, right = st.columns(3)
    left.metric("Inspected risk", f"{risks[index]:,.2f}")
    middle.metric("Inspected expected profit", f"{profits[index]:,.2f}")
    selected = points[index]
    st.caption(f"Inspected portfolio · {selected.status.value}")
    if market.quantity_step:
        right.metric("Inspected maximum loss", f"{selected.max_loss:,.2f}")
    else:
        slope = 2 * selected.standard_deviation * selected.multiplier if selected.multiplier is not None else None
        right.metric("Profit per extra $1 of risk", "—" if slope is None else f"${slope:.3f}",
                     help="Local change in optimal expected profit as you raise the risk limit. Beyond the uncapped optimum it is zero.")

    prices = np.r_[0., basis.knots, 1.2 * basis.maximum_strike]
    heights = basis.payoff(prices, selected.weights)
    shape = go.Figure()
    shape.add_scatter(x=prices, y=heights - selected.costs.net, name="P&L", line=dict(color="#3284ef"))
    shape.add_scatter(x=prices, y=heights, name="Payoff after delivery", line=dict(color="#0d9488", dash="dash"))
    shape.update_layout(xaxis_title="Price at expiry", yaxis_title="Inspected portfolio", height=330,
                        legend=dict(orientation="h"), margin=dict(t=10, b=35))
    st.plotly_chart(shape, width="stretch")
    st.caption("The payoff continues linearly beyond the final breakpoint. Inspecting a point leaves your selected trades unchanged.")
