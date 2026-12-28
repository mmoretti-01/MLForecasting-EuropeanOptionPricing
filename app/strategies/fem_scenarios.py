"""Explore forecast errors without changing the selected trades."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from portfolio.fem import profit_sensitivities, scenario_grid


def scenario_axes(forecast, spot, market_vol):
    mean, vol = forecast.mean, forecast.volatility
    if market_vol is None:
        market_vol = vol
    low, high, bottom, top = st.columns(4)
    minimum = low.number_input("Minimum mean", min_value=0.001, value=min(mean, spot) * 0.8, format="%.3f")
    maximum = high.number_input("Maximum mean", min_value=0.001, value=max(mean, spot) * 1.2, format="%.3f")
    lower = bottom.number_input("Minimum volatility (%)", min_value=0.01, value=min(vol, market_vol) * 50, step=1.0)
    upper = top.number_input("Maximum volatility (%)", min_value=0.01, value=max(vol, market_vol) * 150, step=1.0)
    if minimum >= maximum or lower >= upper:
        st.warning("Choose a maximum above each minimum.")
        return None
    return np.linspace(minimum, maximum, 81), np.linspace(lower, upper, 81) / 100


def plot_scenarios(basis, result, forecast, spot, market_vol, max_std):
    st.caption("Keep the trades, entry costs and expiry fixed. Each cell assumes a different lognormal forecast. Each scenario has equal space on the grid regardless of its likelihood.")
    left, right = st.columns(2)
    metric = left.selectbox("Scenario metric", ("Expected profit", "P&L standard deviation", "Absolute Taylor error"))
    method = "Exact"
    if metric != "P&L standard deviation":
        methods = ("First order", "Second order") if metric == "Absolute Taylor error" else ("Exact", "First order", "Second order")
        method = right.selectbox("Evaluation", methods)

    axes = scenario_axes(forecast, spot, market_vol)
    if axes is None:
        return
    means, volatilities = axes
    x = means - forecast.mean
    y = (volatilities - forecast.volatility) * 100
    profit, risk = scenario_grid(basis, result, forecast.years, means, volatilities)
    values = risk if metric == "P&L standard deviation" else profit
    if method != "Exact":
        sensitivity = profit_sensitivities(basis, forecast, result.weights)
        change = sensitivity.first_order_change if method == "First order" else sensitivity.second_order_change
        estimate = result.expected_profit + change(x[None, :], y[:, None] / 100)
        values = abs(estimate - profit) if metric == "Absolute Taylor error" else estimate
        st.caption("Taylor estimates are local. Contours always use the exact forecast moments.")

    scale = "Viridis"
    lower, upper = 0, max(1e-8, values.max())
    if metric == "Expected profit":
        scale = ["#bb3c32", "#f7f4e9", "#00856e"]
        upper = max(1e-8, abs(values).max())
        lower = -upper
    hover = np.dstack([*np.meshgrid(means, volatilities), profit, risk])
    label = {"Expected profit": "P&L", "P&L standard deviation": "Std. dev.", "Absolute Taylor error": "Error"}[metric]
    details = "Mean %{customdata[0]:,.2f} · Volatility %{customdata[1]:.2%}<br>"
    if method != "Exact":
        details += method + " · " + metric + " %{z:,.2f}<br>"
    details += "Exact profit %{customdata[2]:,.2f}<br>Exact std. dev. %{customdata[3]:,.2f}<extra></extra>"
    fig = go.Figure(go.Heatmap(x=x, y=y, z=values, zmin=lower, zmax=upper, colorscale=scale,
        colorbar=dict(title=label), customdata=hover, hovertemplate=details))

    def contour(surface, level, name, colour, dash):
        if surface.min() < level < surface.max():
            fig.add_contour(x=x, y=y, z=surface, name=name, showscale=False, showlegend=True, hoverinfo="skip",
                            contours=dict(start=level, end=level, size=1, coloring="none"),
                            line=dict(color=colour, dash=dash, width=2, smoothing=0))

    contour(profit, 0, "Exact break-even", "#111111", "solid")
    if max_std is not None:
        contour(risk, max_std, f"Risk limit {max_std:,.2f}", "#2563eb", "dash")
        if risk.min() > max_std:
            st.warning("Every sampled scenario exceeds the P&L standard deviation limit.")
        elif risk.max() <= max_std:
            st.caption("Every sampled scenario satisfies the P&L standard deviation limit.")

    def marker(mean, volatility, name, symbol, colour):
        if means[0] <= mean <= means[-1] and volatilities[0] <= volatility <= volatilities[-1]:
            fig.add_scatter(x=[mean - forecast.mean], y=[100 * (volatility - forecast.volatility)], name=name, mode="markers",
                            marker=dict(symbol=symbol, size=13, color=colour, line=dict(width=2, color="#171717")),
                            hovertemplate=name + f"<br>Mean {mean:,.2f} · Volatility {volatility:.2%}<extra></extra>")

    if forecast.mean == spot and forecast.volatility == market_vol:
        marker(spot, market_vol, "Forecast and market", "diamond", "#fbbf24")
    else:
        marker(forecast.mean, forecast.volatility, "My forecast", "circle", "#ffffff")
        if market_vol is not None:
            marker(spot, market_vol, "Market assumptions", "diamond", "#fbbf24")
    fig.update_layout(xaxis_title="Change in expected expiration price", yaxis_title="Change in annual volatility (percentage points)",
                      legend=dict(orientation="h", y=-0.19), margin=dict(t=15, b=70), height=530)
    st.plotly_chart(fig, width="stretch")
