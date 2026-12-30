"""Shared constraints with independent settings for each page."""

import streamlit as st

from portfolio.fem import TradingLimits


def trading_controls(prefix="fem", historical=False):
    previous = st.session_state[f"{prefix}_limits"]
    quantity = previous.max_quantity
    if historical:
        st.caption("Position sizes use the displayed ask for purchases and bid for sales, rounded down to whole lots.")
    else:
        quantity = st.number_input("Max options per strike and type", min_value=0.0, value=quantity, step=0.1, key=f"{prefix}_quantity_input")
    loss = st.number_input("Max loss at expiry", min_value=0.0, value=previous.max_loss, step=100.0, key=f"{prefix}_loss_input")
    limit = st.checkbox("Limit capital at entry", value=previous.max_purchase is not None, key=f"{prefix}_limit_purchases_input")
    budget = None
    if limit:
        budget = st.number_input("Max capital at entry", min_value=0.0, value=st.session_state.get(f"{prefix}_budget", 1000.0), step=100.0,
                                 key=f"{prefix}_budget_input", help="Includes purchases, the full spot short reserve and spot entry fees. Sale proceeds stay locked.")
        st.session_state[f"{prefix}_budget"] = budget
    limit_risk = st.checkbox("Limit P&L standard deviation", value=previous.max_std is not None, key=f"{prefix}_risk_input")
    max_std = None
    if limit_risk:
        max_std = st.number_input("Max P&L standard deviation at expiry", min_value=0.0, value=st.session_state.get(f"{prefix}_std", 500.0),
                                  step=50.0, key=f"{prefix}_std_input", help="In the same currency as profit. Zero requires constant P&L under the forecast.")
        st.session_state[f"{prefix}_std"] = max_std

    max_spot = None
    if st.checkbox("Limit spot quantity", value=previous.max_spot is not None, key=f"{prefix}_limit_spot"):
        max_spot = st.number_input("Max spot units (long or short)", min_value=0., value=previous.max_spot or 0.,
                                   step=0.001, format="%.6f", key=f"{prefix}_spot_limit", help="Set to zero to use options only.")
    st.caption("Spot shorts reserve the full entry value in cash. Option margin, borrowing and spot exit costs are excluded.")
    limits = TradingLimits(quantity, loss, budget, max_std, max_spot)
    st.session_state[f"{prefix}_limits"] = limits
    return limits


def historical_entry_fee(prefix, default_usd=0., spot=None):
    mode = st.sidebar.selectbox("Entry fee model", ["Percentage of spot", "Fixed USD per option"], key=f"{prefix}_fee_mode")
    if mode == "Fixed USD per option":
        fee = st.sidebar.number_input("Entry fee per option (USD)", min_value=0., value=default_usd, step=0.5, key=f"{prefix}_fee")
        return fee, None
    rate = st.sidebar.number_input("Entry fee (% of spot)", min_value=0., value=0.03, step=0.001, format="%.4f", key=f"{prefix}_rate") / 100
    reference = f"${spot * rate:,.2f} per option" if spot else "Recalculated at each entry"
    st.sidebar.caption(f"{reference}, capped at 12.5% of the premium paid or received. Delivery fees are separate.")
    return 0., rate


def spot_entry_fee(prefix):
    return st.sidebar.number_input("Spot entry fee (%)", min_value=0., value=0.1, step=0.01, format="%.4f",
                                   key=f"{prefix}_spot_fee", help="Assumed percentage of spot value bought or sold.") / 100
