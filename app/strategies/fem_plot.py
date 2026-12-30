"""Compare forecast density, portfolio profit and the contribution of each price."""

import numpy as np
import streamlit as st
from plotly.subplots import make_subplots


def position_label(calls, puts):
    lines = []
    for quantity, name in [(calls, "call"), (puts, "put")]:
        if quantity:
            side = "Long" if quantity > 0 else "Short"
            plural = "" if abs(quantity) == 1 else "s"
            lines.append(f"{side} {abs(quantity):.4g} {name}{plural}")
    return "<br>".join(lines)


def plot_experiment(basis, result, distribution, benchmark=None, outcome=None):
    weights, cost = result.weights, result.costs.net
    first, second, third = st.columns(3)
    show_payoff = first.checkbox("Show payoff after delivery", value=True)
    show_hats = second.checkbox("Show individual weighted hats")
    show_positions = third.checkbox("Show option quantities", value=True)

    # Plot the central 99% of the forecast and include every strike exactly.
    probabilities = np.linspace(0.005, 0.995, 501)
    quantiles = distribution.ppf(probabilities)
    if benchmark is not None:
        quantiles = np.union1d(quantiles, benchmark.distribution.ppf(probabilities))
    grid = np.linspace(min(quantiles[0], basis.minimum_strike), max(quantiles[-1], basis.maximum_strike), 600)
    prices = np.unique(np.r_[grid, quantiles, basis.knots])
    if outcome:
        prices = np.union1d(prices, [outcome.price])
    density = distribution.pdf(prices)
    payoff = basis.payoff(prices, weights)
    pnl = payoff - cost
    weighted = density * pnl

    titles = ["Price density at expiration", "P&L (blue) and payoff (dashed)" if show_payoff else "Profit at expiration", "Probability-weighted P&L"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.085, subplot_titles=titles)
    fig.add_scatter(x=prices, y=density, name="My forecast", mode="lines", fill="tozeroy", line_color="#0d9488", row=1, col=1)
    if benchmark is not None:
        fig.add_scatter(x=prices, y=benchmark.distribution.pdf(prices), name="Market (lognormal)", mode="lines",
                        line=dict(color="#a478ed", dash="dash", width=2.5), row=1, col=1)
    if show_hats:
        for centre, weight in zip(basis.knots, weights[1:-1]):
            if weight:
                fig.add_scatter(x=prices, y=weight * basis.hat(prices, centre), name=f"Hat at {centre:,.2f}", mode="lines", line_width=1, row=2, col=1)
    if show_payoff:
        fig.add_scatter(x=prices, y=payoff, name="Payoff after delivery", mode="lines", line=dict(color="#d69a33", dash="dash"), row=2, col=1)
    fig.add_scatter(x=prices, y=pnl, name="P&L", mode="lines", line=dict(color="#3284ef", width=3), row=2, col=1)
    if outcome:
        fig.add_vline(x=outcome.price, line_dash="dot", line_color="#e69f35", row=2, col=1)
        if outcome.delivery_fee:
            fig.add_scatter(x=[outcome.price], y=[outcome.profit_before_delivery], mode="markers",
                            name="Before delivery fee", marker=dict(size=10, color="#3284ef"), row=2, col=1)
        fig.add_scatter(x=[outcome.price], y=[outcome.profit], mode="markers", name="Expiry P&L",
                        marker=dict(size=13, symbol="diamond", color="#e69f35"),
                        hovertemplate="Expiry %{x:,.2f} · after delivery fee %{y:,.2f}<extra></extra>", row=2, col=1)
        st.caption("The orange diamond shows expiry P&L after the estimated delivery fee. The blue curve includes the same fee.")
    if show_positions:
        active = (result.calls != 0) | (result.puts != 0)
        strikes = basis.strikes[active]
        labels = [position_label(c, p) for c, p in zip(result.calls[active], result.puts[active])]
        heights = basis.payoff(strikes, weights)
        fig.add_scatter(x=strikes, y=heights if show_payoff else heights - cost, text=labels,
                        mode="markers+text" if len(labels) <= 6 else "markers", marker=dict(size=9, color="#a478ed"),
                        textposition="top center", cliponaxis=False, hovertemplate="%{text} at %{x:,.2f}<extra></extra>", row=2, col=1)
        st.caption(f"Spot position {result.spot:+.8g} units. Hover over a marker to see the positions at that strike.")
    for values, colour in [(np.maximum(weighted, 0), "#0d9488"), (np.minimum(weighted, 0), "#e05d47")]:
        fig.add_scatter(x=prices, y=values, mode="lines", line_color=colour, fill="tozeroy", hoverinfo="skip", row=3, col=1)
    fig.add_scatter(x=prices, y=weighted, name="Weighted P&L", mode="lines", line_width=0, row=3, col=1)

    for trace in fig.data:
        trace.showlegend = trace.yaxis == "y"
    fig.update_layout(height=760, hovermode="x unified", legend=dict(orientation="h", y=1.09, x=0.5, xanchor="center"), margin=dict(t=85, b=20, l=15, r=15))
    fig.update_xaxes(title_text="Underlying price at expiration", row=3, col=1)
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, width="stretch")
    st.caption("The signed area under weighted P&L gives expected profit. The chart spans at least 99% of forecast probability. Calculations include the tails.")
