"""Explore signed payoff weights against market quotes and a forecast."""

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix

from .fem_market import market_setup
from .trading_controls import trading_controls
from .fem_outcome import historical_outcome
from .fem_forecast import show_overview
from portfolio.fem import ForecastMoments, SolverStatus, TradingLimits, optimise
from portfolio.fem.solvers import SolverTimeout
from .fem_comparison import plot_comparison
from .fem_frontier import plot_frontier
from .fem_plot import plot_experiment
from .fem_scenarios import plot_scenarios


solve_portfolio = st.cache_data(optimise, show_spinner="Optimising the portfolio…", max_entries=4,
                                hash_funcs={csr_matrix: lambda matrix: matrix.toarray()})


def show_positions(basis, result, coin):
    st.markdown(f"**Spot position**  {result.spot:+.8g} {coin or 'units'}")
    rows = pd.DataFrame({"Strike": basis.strikes, "Payoff height": basis.payoff(basis.strikes, result.weights),
                         "Calls": result.calls, "Puts": result.puts})
    st.dataframe(rows, hide_index=True, width="stretch", height=280)
    st.caption("Positive quantities are long, negative quantities are short. Heights exclude entry costs.")


def show_metrics(result):
    costs = result.costs
    left, right = st.columns(2)
    left.metric("Expected profit", f"{result.expected_profit:,.2f}", help="Forecast average of your P&L across all expiration prices.")
    right.metric("Net entry cost", f"{costs.net:,.2f}", help="A negative cost means you receive a credit.")
    left.metric("Maximum profit", "Unlimited" if np.isinf(result.max_profit) else f"{result.max_profit:,.2f}", help="Best P&L at expiry. A negative value means every outcome loses money.")
    right.metric("Maximum loss", f"{result.max_loss:,.2f}")
    left.metric("Capital used", f"{costs.budget_used:,.2f}")
    right.metric("Spot short reserve", f"{costs.collateral:,.2f}")
    with st.expander("Entry costs and expected payoff"):
        left, right = st.columns(2)
        left.metric("Gross purchase cost", f"{costs.purchases:,.2f}", help="Ask prices plus buying fees.")
        right.metric("Sale proceeds", f"{costs.proceeds:,.2f}", help="Bid prices less selling fees.")
        left.metric("Entry fees", f"{costs.fees:,.2f}")
        right.metric("Spread cost", "—" if np.isnan(costs.spread_cost) else f"{costs.spread_cost:,.2f}", help="Unavailable when a traded strike lacks a midpoint.")
        left.metric("Expected payoff after delivery", f"{result.expected_payoff:,.2f}")


def render_fem_page():
    try:
        setup = market_setup()
    except ValueError as error:
        st.warning(str(error))
        return
    market, basis = setup.market, setup.basis
    forecast, benchmark = setup.forecast, setup.benchmark
    historical = market.strikes is not None
    market_vol = benchmark.volatility if benchmark else None
    show_overview(setup.spot, setup.forward, market_vol, forecast)
    st.subheader("Portfolio construction")
    if historical:
        st.caption("P&L and risk limits include entry costs and estimated delivery fees. Friday expiries incur fees. Other days are assumed exempt.")
    moments = ForecastMoments.from_forecast(basis, forecast)
    if "fem_limits" not in st.session_state:
        st.session_state.fem_limits = TradingLimits(2.0, 1000.0, 1000.0)

    inputs, results = st.columns([3, 2], gap="large")
    with inputs:
        limits = trading_controls(historical=historical)
        seconds = st.selectbox("Portfolio search time (seconds)", [10, 30, 60]) if market.quantity_step else 10
        try:
            result = solve_portfolio(basis, market, moments, limits, time_limit=seconds, allow_partial=True)
        except SolverTimeout:
            st.warning(f"No verified portfolio was found within {seconds} seconds. Try a longer search or a smaller strike grid.")
            return
        except ValueError as error:
            st.error(f"Could not optimise the portfolio. {error}")
            return
        if result.status == SolverStatus.FEASIBLE:
            st.warning(f"The {seconds}-second search ended before optimality was proven. The displayed trades satisfy your limits.")
        elif result.status == SolverStatus.APPROXIMATE:
            st.warning("The solver reached reduced accuracy. The displayed trades passed the limit checks.")
        elif not result.quantities.any():
            st.info("No trade is optimal under these assumptions and limits.")
        show_positions(basis, result, setup.coin)
    with results:
        st.markdown(f"**Portfolio · {result.status.value}**")
        show_metrics(result)
        if limits.max_std and result.multiplier is not None:
            st.caption(f"Expected profit per extra dollar of risk at this limit is {2 * limits.max_std * result.multiplier:.3f}.")

    outcome = historical_outcome(setup, result) if historical else None
    distribution = forecast.distribution
    profile = result.profile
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

    with st.expander("Option quotes and positions"):
        st.caption("Buys use the ask and sales use the bid. Prices exclude fees. Missing sides cannot be traded.")
        for name, quotes, positions in [("Calls", market.calls, result.calls), ("Puts", market.puts, result.puts)]:
            st.markdown(f"**{name}**")
            rows = pd.DataFrame({"Strike": basis.strikes, "Bid": quotes.bid, "Midpoint": quotes.midpoint,
                                 "Ask": quotes.ask, "Position": positions, "Buy fee": market.entry_fees(quotes.ask),
                                 "Sell fee": market.entry_fees(quotes.bid)})
            if historical:
                rows["Max buy"], rows["Max sell"] = np.split(quotes.caps(market.quantity_step), 2)
            st.dataframe(rows, hide_index=True, width="stretch")

    labels = ["Portfolio P&L", "Efficient frontier", "Scenario analysis"]
    if not historical:
        labels.append("Densities & payoff shape")
    tabs = st.tabs(labels, key=f"fem_tabs_{historical}", on_change="rerun")
    analysis, frontier, scenarios = tabs[:3]
    if analysis.open:
        with analysis:
            if benchmark is None:
                st.caption("Market curve unavailable. No valid forward or insufficient mark IVs around it.")
            elif historical:
                st.caption("The dashed curve approximates market pricing with one volatility. Only your forecast weights P&L.")
            plot_experiment(basis, result, distribution, benchmark, outcome)
    if frontier.open:
        with frontier:
            plot_frontier(basis, market, moments, limits, result)
    if scenarios.open:
        with scenarios:
            plot_scenarios(basis, result, forecast, setup.forward or setup.spot, market_vol, limits.max_std)
    if not historical and tabs[3].open:
        with tabs[3]:
            edge = moments.g[2:-2] - basis.B.T @ market.calls.midpoint
            plot_comparison(basis, result.weights, distribution, benchmark.distribution, edge)
