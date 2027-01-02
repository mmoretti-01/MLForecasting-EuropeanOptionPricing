"""Explore signed payoff weights against market quotes and a forecast."""

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix

from .fem_market import market_setup
from .trading_controls import DEFAULT_LIMITS, trading_controls
from .fem_outcome import historical_outcome
from .fem_forecast import show_overview
from portfolio.fem import ForecastMoments, SolverStatus, optimise
from portfolio.fem.solvers import SolverTimeout
from .fem_comparison import plot_comparison
from .fem_frontier import plot_frontier, sparse_key
from .fem_plot import plot_experiment
from .fem_scenarios import plot_scenarios


solve_portfolio = st.cache_data(
    optimise, show_spinner="Optimising the portfolio…", max_entries=4, hash_funcs={csr_matrix: sparse_key}
)


def show_positions(basis, result, coin):
    st.markdown(f"**Spot position**  {result.spot:+.8g} {coin or 'units'}")
    rows = pd.DataFrame(
        {
            "Strike": basis.strikes,
            "Payoff height": basis.payoff(basis.strikes, result.weights),
            "Calls": result.calls,
            "Puts": result.puts,
        }
    )
    st.dataframe(rows, hide_index=True, width="stretch", height=280)


def show_metrics(result, ui=st):
    costs = result.costs
    collateral = 0.0 if abs(costs.collateral) < 0.005 else costs.collateral
    details = pd.DataFrame(
        {
            "Portfolio detail": ["Net entry cost", "Maximum profit", "Capital used", "Spot short reserve"],
            "Value": [
                f"{costs.net:,.2f}",
                "Unlimited" if np.isinf(result.max_profit) else f"{result.max_profit:,.2f}",
                f"{costs.budget_used:,.2f}",
                f"{collateral:,.2f}",
            ],
        }
    )
    costs_table = pd.DataFrame(
        {
            "Entry cost detail": ["Gross purchase cost", "Sale proceeds", "Entry fees", "Spread cost"],
            "Value": [
                f"{costs.purchases:,.2f}",
                f"{costs.proceeds:,.2f}",
                f"{costs.fees:,.2f}",
                "—" if np.isnan(costs.spread_cost) else f"{costs.spread_cost:,.2f}",
            ],
        }
    )
    ui.dataframe(details, hide_index=True, width="stretch")
    ui.dataframe(costs_table, hide_index=True, width="stretch")


def show_probability_bar(profit, loss, even, ui=st):
    segments = (("win", profit, "#22c55e"), ("loss", loss, "#ef4444"), ("break-even", even, "#737373"))
    pieces = "".join(
        f'<div title="{label.title()} {value:.1%}" style="width:{max(0.0, value) * 100:.4f}%;background:{colour};height:12px"></div>'
        for label, value, colour in segments
        if value > 0
    )
    ui.markdown(
        f'<div role="img" aria-label="Win {profit:.1%}, loss {loss:.1%}, break-even {even:.1%}" '
        f'style="display:flex;width:100%;height:12px;border-radius:999px;overflow:hidden;background:#303030">{pieces}</div>',
        unsafe_allow_html=True,
    )


def show_summary(setup, result, outcome, official, seconds):
    historical = setup.expiry is not None
    profit, loss, even = result.profile.outcome_probabilities(setup.forecast.distribution)
    st.subheader("At a glance")
    st.caption(f"Optimisation status · {result.status.value}")
    if result.status == SolverStatus.FEASIBLE:
        st.warning(
            f"The {seconds}-second search ended before optimality was proven. The displayed trades satisfy your limits."
        )
    elif result.status == SolverStatus.APPROXIMATE:
        st.warning("The solver reached reduced accuracy. The displayed trades passed the limit checks.")
    elif not result.quantities.any():
        st.info("No trade is optimal under these assumptions and limits.")
    if historical:
        if outcome:
            st.metric("Expiry price" if official else "Expiry price (proxy)", f"${outcome.price:,.2f}")
        elif setup.expiry <= pd.Timestamp.now(tz="UTC"):
            st.info("No price at expiry is available. Update delivery prices under Archive → Options.")
        expected, realised = st.columns(2)
        label = "Estimated profit (proxy)" if outcome and not official else "Realised profit"
        realised.metric(label, f"${outcome.profit:,.2f}" if outcome else "—")
    else:
        expected = st
    expected.metric("Expected profit", f"${result.expected_profit:,.2f}")
    maximum_profit, maximum_loss = st.columns(2)
    maximum_profit.metric("Maximum profit", "Unlimited" if np.isinf(result.max_profit) else f"${result.max_profit:,.2f}")
    maximum_loss.metric("Maximum loss", f"${result.max_loss:,.2f}")
    if even > 0:
        win_col, loss_col, break_even_col = st.columns(3)
        break_even_col.metric("Chance of break-even", f"{even:.1%}")
    else:
        win_col, loss_col = st.columns(2)
    win_col.metric("Chance of profit", f"{profit:.1%}")
    loss_col.metric("Chance of loss", f"{loss:.1%}")
    show_probability_bar(profit, loss, even)


def show_risk(result, forecast):
    risk_panel = st.expander("Costs, capital & risk", expanded=False)
    show_metrics(result, ui=risk_panel)
    risk_panel.markdown("**Forecast risk at expiry**")
    risk_panel.metric(
        "P&L standard deviation",
        f"{result.standard_deviation:,.2f}",
        help="Standard deviation under your price forecast. Fixed entry costs shift the mean only.",
    )
    confidence = risk_panel.slider("Tail-risk confidence (%)", 50, 99, 95)
    var, es = result.profile.tail_risk(forecast, confidence / 100)
    cutoff, shortfall = risk_panel.columns(2)
    cutoff.metric(
        f"Value at Risk ({confidence}%)",
        f"{var:,.2f}",
        help="Loss exceeds this amount with at most the remaining tail probability.",
    )
    shortfall.metric(
        "Expected Shortfall",
        f"{es:,.2f}",
        help=f"Average loss in the worst {100 - confidence}% of outcomes, including ties at the cutoff.",
    )


def render_fem_page():
    view = st.session_state.get("strategy_view", "Market & forecast")
    if view == "Market & forecast":
        st.session_state.pop("fem_setup", None)
        st.subheader("Market snapshot")
        snapshot = st.container()
        try:
            setup = market_setup()
        except ValueError as error:
            st.warning(str(error))
            return
        st.session_state.fem_setup = setup
        market_vol = setup.benchmark.volatility if setup.benchmark else None
        with snapshot:
            show_overview(setup.spot, setup.forward, market_vol, setup.forecast)
        return

    setup = st.session_state.get("fem_setup")
    if setup is None:
        st.info("Start with Market & forecast to configure the inputs.")
        return
    market, basis = setup.market, setup.basis
    forecast, benchmark = setup.forecast, setup.benchmark
    historical = setup.expiry is not None
    market_vol = benchmark.volatility if benchmark else None

    prefix = "historical" if historical else "simulated"
    limits_key = f"{prefix}_limits"
    if view == "Constraints":
        st.subheader("Portfolio constraints")
        if historical:
            st.caption(
                "P&L and risk limits include entry costs and estimated delivery fees. Friday expiries incur fees. Other days are assumed exempt."
            )
        st.session_state[limits_key] = trading_controls(prefix, historical=historical)
        if market.quantity_step:
            st.session_state.fem_search_seconds = st.selectbox(
                "Portfolio search time (seconds)", [10, 30, 60], key="search_time", persist_state="page"
            )
        return

    limits = st.session_state.get(limits_key, DEFAULT_LIMITS)
    seconds = st.session_state.get("fem_search_seconds", 10) if market.quantity_step else 10
    try:
        moments = ForecastMoments.from_forecast(basis, forecast)
        result = solve_portfolio(basis, market, moments, limits, time_limit=seconds, allow_partial=True)
    except SolverTimeout:
        st.warning(
            f"No verified portfolio was found within {seconds} seconds. Try a longer search or a smaller strike grid."
        )
        return
    except ValueError as error:
        st.error(f"Could not optimise the portfolio. {error}")
        return

    outcome, official = historical_outcome(setup, result) if historical else (None, False)
    show_summary(setup, result, outcome, official, seconds)
    show_risk(result, forecast)
    distribution = forecast.distribution
    labels = ["Portfolio P&L", "Efficient frontier", "Scenario analysis", "Positions"]
    if not historical:
        labels.append("Densities & payoff shape")
    tabs = st.tabs(labels, key=f"fem_tabs_{historical}", on_change="rerun")
    analysis, frontier, scenarios = tabs[:3]
    if analysis.open:
        with analysis:
            plot_experiment(basis, result, distribution, benchmark, outcome)
    if frontier.open:
        with frontier:
            plot_frontier(basis, market, moments, limits, result)
    if scenarios.open:
        with scenarios:
            plot_scenarios(basis, result, forecast, setup.forward or setup.spot, market_vol, limits.max_std)
    positions = tabs[3]
    if positions.open:
        with positions:
            show_positions(basis, result, setup.coin)
            with st.expander("Option quotes"):
                for name, quotes, quantities in [("Calls", market.calls, result.calls), ("Puts", market.puts, result.puts)]:
                    st.markdown(f"**{name}**")
                    rows = pd.DataFrame(
                        {
                            "Strike": basis.strikes,
                            "Bid": quotes.bid,
                            "Midpoint": quotes.midpoint,
                            "Ask": quotes.ask,
                            "Position": quantities,
                            "Buy fee": market.entry_fees(quotes.ask),
                            "Sell fee": market.entry_fees(quotes.bid),
                        }
                    )
                    if historical:
                        rows["Max buy"], rows["Max sell"] = np.split(quotes.caps(market.quantity_step), 2)
                    st.dataframe(rows, hide_index=True, width="stretch")
    if not historical and tabs[4].open:
        with tabs[4]:
            edge = moments.g[2:-2] - basis.B.T @ market.calls.midpoint
            plot_comparison(basis, result.weights, distribution, benchmark.distribution, edge)
