"""Explore signed payoff weights against market quotes and a forecast."""

import numpy as np
import pandas as pd
import streamlit as st

from .fem_market import historical_market, simulated_market
from portfolio.forecasts import LognormalForecast
from portfolio.fem import ForecastMoments, MarketQuotes, TradingLimits, evaluate, optimise, optimal_weights
from .fem_comparison import plot_comparison
from .fem_frontier import plot_frontier
from .fem_plot import plot_experiment
from .fem_scenarios import plot_scenarios


def reset_weights(basis, zero=False):
    heights = np.minimum(basis.centres - basis.minimum_strike, basis.maximum_strike - basis.centres)
    st.session_state.fem_basis = basis
    st.session_state.fem_manual = np.zeros_like(heights) if zero else 2000 * heights / heights.max()
    st.session_state.fem_initial = None


def manual_weights(basis):
    reset, clear = st.columns(2)
    triangle = reset.button("Reset triangle", width="stretch")
    zero = clear.button("Zero weights", width="stretch")
    if triangle or zero:
        reset_weights(basis, zero)

    # Streamlit replays edits on the initial rows. Keep a separate copy when the editor is hidden.
    if st.session_state.fem_initial is None:
        st.session_state.fem_initial = st.session_state.fem_manual.copy()
        st.session_state.fem_version = st.session_state.get("fem_version", 0) + 1
    key = f"fem_weights_{st.session_state.fem_version}"
    rows = pd.DataFrame({"Strike": basis.centres, "Weight": st.session_state.fem_initial})
    columns = {"Weight": st.column_config.NumberColumn(required=True, format="%.2f")}
    edited = st.data_editor(rows, disabled=["Strike"], column_config=columns, hide_index=True, width="stretch", height=280, key=key)
    st.session_state.fem_manual = edited["Weight"].to_numpy()
    return st.session_state.fem_manual


def trading_controls():
    previous = st.session_state.fem_limits
    left, right = st.columns(2)
    quantity = left.number_input("Max calls per strike", min_value=0.0, value=previous.max_quantity, step=0.1, key="fem_quantity_input")
    loss = right.number_input("Max loss at expiry", min_value=0.0, value=previous.max_loss, step=100.0, key="fem_loss_input")
    limit = st.checkbox("Limit gross purchase cost", value=previous.max_purchase is not None, key="fem_limit_purchases_input")
    budget = None
    if limit:
        budget = st.number_input("Max gross purchase cost", min_value=0.0, value=st.session_state.get("fem_budget", 1000.0), step=100.0,
                                 key="fem_budget_input", help="Includes ask prices and fees on purchases. Sales do not increase this budget.")
        st.session_state.fem_budget = budget
    limit_risk = st.checkbox("Limit P&L standard deviation", value=previous.max_std is not None, key="fem_risk_input")
    max_std = None
    if limit_risk:
        max_std = st.number_input("Max P&L standard deviation at expiry", min_value=0.0, value=st.session_state.get("fem_std", 500.0),
                                  step=50.0, key="fem_std_input", help="In the same currency as profit. Zero selects no trade.")
        st.session_state.fem_std = max_std

    limits = TradingLimits(quantity, loss, budget, max_std)
    st.session_state.fem_limits = limits
    return limits


def optimised_portfolio(basis, market, moments, edge):
    st.session_state.fem_initial = None
    methods = ("Trading limits", "L² norm")
    method = "Trading limits" if market.strikes is not None or market.quantity_step else st.radio("Optimisation constraint", methods, index=st.session_state.get("fem_method", 0), horizontal=True, key="fem_method_input")
    st.session_state.fem_method = methods.index(method)
    if method == "Trading limits":
        limits = trading_controls()
        result = optimise(basis, market, moments, limits)
        multiplier = result.multiplier
        if limits.max_std is not None and multiplier is not None:
            st.caption(f"Variance multiplier λ = {multiplier:.6g}. One extra dollar of standard deviation is worth about ${2 * limits.max_std * multiplier:.3f} in expected profit near this limit.")
        if market.strikes is None and (market.fee or market.spread):
            baseline = optimise(basis, MarketQuotes(market.premiums, quantity_step=market.quantity_step), moments, limits)
            st.caption(f"With zero fees and spread, the best expected profit under the same limits is {baseline.expected_profit:,.2f}.")
        if np.allclose(result.weights, 0):
            st.info("No trade is optimal under these assumptions and limits.")
        st.caption(f"Largest position: {np.max(np.abs(result.quantities)):.4g} calls. Limits apply to long and short positions.")
    else:
        radius = st.number_input("L² norm limit R", min_value=0.0, value=st.session_state.get("fem_radius", 100000.0), step=10000.0, key="fem_limit")
        st.session_state.fem_radius = radius
        result = evaluate(basis, market, moments, optimal_weights(basis, edge, radius))
        st.caption("L² optimises the shape at midpoint prices. Reported P&L includes execution costs. Trading limits do not apply.")

    rows = pd.DataFrame({"Strike": basis.strikes, "Payoff height": np.r_[0, result.weights, 0],
                         "Call quantity": result.quantities, "Midpoint edge": np.r_[np.nan, edge, np.nan]})
    if market.strikes is not None:
        rows["Max buy"], rows["Max sell"] = np.split(market.quantity_caps(limits.max_quantity), 2)
    columns = {"Payoff height": st.column_config.NumberColumn(format="%.2f", help="Gross payoff at this strike, before premiums."),
               "Call quantity": st.column_config.NumberColumn(format="%.5f", help="Positive buys calls, negative sells calls."),
               "Midpoint edge": st.column_config.NumberColumn(help="Expected profit per unit hat before fees and spread. There are no hats at the outer strikes.")}
    st.dataframe(rows, column_config=columns, hide_index=True, width="stretch", height=280)
    return result


def show_metrics(basis, result):
    costs = result.costs
    left, right = st.columns(2)
    left.metric("Expected profit", f"{result.expected_profit:,.2f}", help="Forecast average of your P&L across all expiration prices.")
    right.metric("Net entry cost", f"{costs.net:,.2f}", help="A negative cost means you receive a credit.")
    left.metric("Gross purchase cost", f"{costs.purchases:,.2f}", help="Ask prices plus buying fees.")
    right.metric("Sale proceeds", f"{costs.proceeds:,.2f}", help="Bid prices less selling fees.")
    left.metric("Entry fees", f"{costs.fees:,.2f}")
    right.metric("Spread cost", "—" if np.isnan(costs.spread_cost) else f"{costs.spread_cost:,.2f}", help="Unavailable when a traded strike lacks a midpoint.")
    left.metric("Maximum profit", f"{result.max_profit:,.2f}", help="Best P&L at expiry. A negative value means every outcome loses money.")
    right.metric("Maximum loss", f"{result.max_loss:,.2f}")
    left.metric("Expected payoff", f"{result.expected_payoff:,.2f}")
    right.metric("L² norm", f"{basis.norm(result.weights):,.2f}")


def render_fem_page():
    mode = st.radio("Weight selection", ("Optimal", "Manual"), horizontal=True, label_visibility="collapsed")
    source = st.sidebar.radio("Market", ("Simulated market", "Historical market"))
    historical = source == "Historical market"
    try:
        basis, market, spot, benchmark, years = historical_market() if historical else simulated_market()
    except ValueError as error:
        st.warning(str(error))
        return
    market_vol = None if historical else benchmark.volatility
    premiums = market.premiums

    st.sidebar.subheader("My lognormal forecast")
    if not historical and st.sidebar.checkbox("Match market assumptions"):
        mean, forecast_vol = spot, market_vol
        st.sidebar.caption("At matching forecasts, expected profit equals zero before costs. Any execution costs reduce it.")
    else:
        mean = st.sidebar.number_input("Expected price at expiration", min_value=0.01, value=spot if historical else 95000.0)
        forecast_vol = st.sidebar.number_input("Forecast volatility (% annual)", min_value=0.1, max_value=300.0, value=45.0, step=1.0) / 100

    forecast = LognormalForecast(mean, forecast_vol, years)
    moments = ForecastMoments.from_forecast(basis, forecast)
    unit_costs = basis.B.T @ premiums
    # Identical densities have zero edge. Do not optimise quadrature noise.
    if mean == spot and forecast_vol == market_vol:
        moments = ForecastMoments(unit_costs, moments.mass_matrix)
    edge = moments.g - unit_costs

    if st.session_state.get("fem_basis") != basis or "fem_manual" not in st.session_state:
        reset_weights(basis, zero=historical or market.quantity_step > 0)

    if "fem_limits" not in st.session_state:
        st.session_state.fem_limits = TradingLimits(2.0, 1000.0)

    inputs, results = st.columns([3, 2], gap="large")
    with inputs:
        if mode == "Manual":
            st.caption("Edit the payoff heights. The two outer strikes stay at zero.")
            try:
                result = evaluate(basis, market, moments, manual_weights(basis))
            except ValueError as error:
                st.warning(str(error))
                return
        else:
            try:
                result = optimised_portfolio(basis, market, moments, edge)
            except ValueError as error:
                st.error(f"Could not optimise the portfolio. {error}")
                return

    with results:
        st.markdown(f"**{mode} portfolio**")
        show_metrics(basis, result)

    distribution = forecast.distribution
    profile = basis.profit_profile(result.weights, result.costs.net)
    profit, loss, even = profile.outcome_probabilities(distribution)
    st.markdown("**Forecast risk at expiry**")
    left, middle, right, risk = st.columns(4)
    risk.metric("P&L standard deviation", f"{result.standard_deviation:,.2f}", help="Standard deviation under your price forecast. Fixed entry costs shift the mean only.")
    left.metric("Profit", f"{profit:.2%}")
    middle.metric("Loss", f"{loss:.2%}")
    right.metric("Break-even", f"{even:.2%}", help="Only flat zero-profit intervals have positive probability under a continuous forecast.")

    level, cutoff, shortfall = st.columns(3)
    confidence = level.slider("Confidence (%)", 50, 99, 95)
    var, es = profile.tail_risk(forecast, confidence / 100)
    cutoff.metric(f"Value at Risk ({confidence}%)", f"{var:,.2f}", help="Loss exceeds this amount with at most the remaining tail probability.")
    shortfall.metric("Expected Shortfall", f"{es:,.2f}", help=f"Average loss in the worst {100 - confidence}% of outcomes, including ties at the cutoff.")
    st.caption("Losses are positive here. A negative value represents a gain. Changing confidence leaves your trades unchanged.")

    with st.expander("Replicating calls and unit hats"):
        st.caption("Positive quantities buy calls. Negative quantities sell them. Quotes exclude fees. Hat costs and edges use midpoints before trading costs.")
        calls = pd.DataFrame({"Strike": basis.strikes, "Bid": market.bid, "Midpoint": premiums, "Ask": market.ask,
                              "Call quantity": result.quantities,
                              "Unit hat cost": np.r_[np.nan, unit_costs, np.nan], "Midpoint edge": np.r_[np.nan, edge, np.nan]})
        if historical:
            calls["Bid size"] = market.bid_size
            calls["Ask size"] = market.ask_size
            st.caption("Midpoint edges are blank when a required quote is missing. The optimiser uses each available side independently.")
        st.dataframe(calls, hide_index=True, width="stretch")

    labels = ["Portfolio P&L", "Efficient frontier", "Scenario analysis"]
    if not historical:
        labels.append("Densities & payoff shape")
    tabs = st.tabs(labels, key=f"fem_tabs_{source}", on_change="rerun")
    analysis, frontier, scenarios = tabs[:3]
    if analysis.open:
        with analysis:
            if benchmark is None:
                st.caption("Market curve unavailable. No valid forward or insufficient mark IVs around it.")
            else:
                label = "Forward" if historical else "Simulated mean"
                vol_label = "ATM mark IV" if historical else "Simulated IV"
                st.caption(f"**My forecast** · mean {mean:,.2f} USD · volatility {forecast_vol:.2%}   |   "
                           f"**{label}** · {benchmark.mean:,.2f} USD · {vol_label} {benchmark.volatility:.2%}")
                if historical:
                    st.caption("The dashed curve approximates market pricing with one volatility. Only your forecast weights P&L.")
            plot_experiment(basis, result.weights, distribution, result.costs.net, edge, benchmark)
    if frontier.open:
        with frontier:
            plot_frontier(basis, market, moments, st.session_state.fem_limits, result, mode)
    if scenarios.open:
        with scenarios:
            max_std = st.session_state.fem_limits.max_std if mode == "Optimal" and st.session_state.fem_method == 0 else None
            plot_scenarios(basis, result, forecast, spot, market_vol, max_std)
    if not historical and tabs[3].open:
        with tabs[3]:
            plot_comparison(basis, result.weights, mode, distribution, benchmark.distribution, edge)
