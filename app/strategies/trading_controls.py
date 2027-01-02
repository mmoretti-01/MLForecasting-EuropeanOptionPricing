"""Shared constraints with independent settings for each page."""

import streamlit as st

from portfolio.fem import TradingLimits


DEFAULT_LIMITS = TradingLimits(2.0, 1000.0, 1000.0)


def trading_controls(prefix, historical=False, ui=st):
    quantity = DEFAULT_LIMITS.max_quantity
    if historical:
        ui.caption("Position sizes use the displayed ask for purchases and bid for sales, rounded down to whole lots.")
    else:
        quantity = ui.number_input(
            "Max options per strike and type",
            min_value=0.0,
            value=quantity,
            step=0.1,
            key=f"{prefix}_quantity",
            persist_state="page",
        )
    loss = ui.number_input(
        "Max loss at expiry",
        min_value=0.0,
        value=DEFAULT_LIMITS.max_loss,
        step=100.0,
        key=f"{prefix}_loss",
        persist_state="page",
    )
    budget = None
    if ui.checkbox("Limit capital at entry", value=True, key=f"{prefix}_limit_purchases", persist_state="page"):
        budget = ui.number_input(
            "Max capital at entry",
            min_value=0.0,
            value=DEFAULT_LIMITS.max_purchase,
            step=100.0,
            key=f"{prefix}_budget",
            persist_state="page",
            help="Includes purchases, the full spot short reserve and spot entry fees. Sale proceeds stay locked.",
        )
    max_std = None
    if ui.checkbox("Limit P&L standard deviation", key=f"{prefix}_risk", persist_state="page"):
        max_std = ui.number_input(
            "Max P&L standard deviation at expiry",
            min_value=0.0,
            value=500.0,
            step=50.0,
            key=f"{prefix}_std",
            persist_state="page",
            help="Zero requires constant P&L under the forecast.",
        )
    max_spot = None
    if ui.checkbox("Limit spot quantity", key=f"{prefix}_limit_spot", persist_state="page"):
        max_spot = ui.number_input(
            "Max spot units (long or short)",
            min_value=0.0,
            value=0.0,
            step=0.001,
            format="%.6f",
            key=f"{prefix}_spot_limit",
            help="Set to zero to use options only.",
            persist_state="page",
        )
    ui.caption(
        "Spot shorts reserve the full entry value in cash. Option margin, borrowing and spot exit costs are excluded."
    )
    return TradingLimits(quantity, loss, budget, max_std, max_spot)


def historical_entry_fee(prefix, default_usd=0.0, spot=None, ui=st):
    mode = ui.selectbox(
        "Entry fee model", ["Percentage of spot", "Fixed USD per option"], key=f"{prefix}_fee_mode", persist_state="page"
    )
    if mode == "Fixed USD per option":
        fee = ui.number_input(
            "Entry fee per option (USD)",
            min_value=0.0,
            value=default_usd,
            step=0.5,
            key=f"{prefix}_fee",
            persist_state="page",
        )
        return fee, None
    rate = (
        ui.number_input(
            "Entry fee (% of spot)",
            min_value=0.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            key=f"{prefix}_rate",
            persist_state="page",
        )
        / 100
    )
    reference = f"${spot * rate:,.2f} per option" if spot else "Recalculated at each entry"
    ui.caption(f"{reference}, capped at 12.5% of the premium paid or received. Delivery fees are separate.")
    return 0.0, rate


def spot_entry_fee(prefix, ui=st):
    return (
        ui.number_input(
            "Spot entry fee (%)",
            min_value=0.0,
            value=0.1,
            step=0.01,
            format="%.4f",
            key=f"{prefix}_spot_fee",
            help="Assumed percentage of spot value bought or sold.",
            persist_state="page",
        )
        / 100
    )
