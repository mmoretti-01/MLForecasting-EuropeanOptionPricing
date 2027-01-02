"""Build and inspect option portfolios."""

from datetime import datetime, timedelta, timezone
from math import inf

import streamlit as st

from .fem_page import render_fem_page
from .portfolio_editor import edit_portfolio
from .visualisation import plot_portfolio


def break_even_label(low, high):
    if low == high:
        return f"{low:,.2f}"
    if high == inf:
        return f"≥ {low:,.2f}"
    return f"{low:,.2f} – {high:,.2f}"


def render_strategies_page():
    st.header("Strategy")
    if st.session_state.get("strategy_mode", "FEM Optimiser") == "FEM Optimiser":
        return render_fem_page()

    view = st.session_state.get("strategy_editor_view", "Configuration")
    if view == "Configuration":
        st.session_state.pop("strategy_portfolio", None)
        st.subheader("Portfolio setup")
        identity, pricing = st.columns(2)
        ticker = identity.text_input("Underlying", "BTCUSDT", key="editor_ticker", persist_state="page").strip()
        spot = identity.number_input("Current spot", min_value=0.01, value=90000.0, key="editor_spot", persist_state="page")
        days = pricing.number_input(
            "Time to expiry (days)", min_value=1, max_value=730, value=30, key="editor_days", persist_state="page"
        )
        strategy = pricing.selectbox(
            "Starting portfolio",
            ("Covered call", "Protective put", "Long straddle", "Custom"),
            key="editor_strategy",
            persist_state="page",
        )
        if strategy != "Custom":
            st.caption(
                "Changing the starting portfolio replaces the table. Reset it to apply the current spot and example premiums."
            )
        if not ticker:
            st.info("Enter an underlying to continue.")
            return
        expiry = datetime.now(timezone.utc) + timedelta(days=days)
        st.markdown(f"**Positions · {ticker} · {days} days to expiry**")
        st.caption(
            "Use positive quantities for long positions and negative quantities for shorts. Enter prices per unit. Underlying positions ignore the strike."
        )
        try:
            portfolio = edit_portfolio(strategy, ticker, spot, expiry)
        except ValueError as error:
            st.info(str(error))
            return
        st.session_state.strategy_portfolio = portfolio
        st.session_state.strategy_spot = spot
        return

    portfolio = st.session_state.get("strategy_portfolio")
    spot = st.session_state.get("strategy_spot", 90000.0)
    st.subheader("Portfolio results")
    if portfolio is None or not portfolio.positions:
        st.info("Add a position in Configuration to see the portfolio statistics.")
        return
    cost, profit, loss = st.columns(3)
    cost.metric("Net entry cost", f"{portfolio.entry_cost():,.2f}")
    max_profit, max_loss = portfolio.max_profit(), portfolio.max_loss()
    profit.metric("Maximum profit", "Unlimited" if max_profit == inf else f"{max_profit:,.2f}")
    loss.metric("Maximum loss", "Unlimited" if max_loss == inf else f"{max_loss:,.2f}")
    levels = [break_even_label(low, high) for low, high in portfolio.break_even_ranges()]
    st.markdown("**Break-even prices**  " + (" · ".join(levels) or "None"))
    st.caption("A negative entry cost means you receive a credit. Amounts exclude fees and financing.")
    plot_portfolio(portfolio, spot)
