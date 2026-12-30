"""Look up expiry data only after portfolio construction."""

import pandas as pd
import streamlit as st

from data.option_data import OptionData
from data.providers.binance import DATA_FILE
from portfolio.fem.settlement import settle
from .fem_market import archived_close


def historical_outcome(setup, result):
    coin, expiry = setup.coin, setup.expiry
    if expiry > pd.Timestamp.now(tz="UTC"):
        return None

    st.subheader("Historical outcome")
    price = OptionData(coin).delivery_price(expiry)
    official = price is not None
    if not official and DATA_FILE.exists():
        close = archived_close(coin + "USDT", expiry, DATA_FILE.stat().st_mtime_ns)
        if close and close[0] == expiry:
            price = close[1]
    if price is None:
        st.info("No price at expiry. Update delivery prices under Archive → Options.")
        return None

    # Deribit BTC and ETH daily expiries are exempt from the delivery fee.
    daily = expiry.weekday() != 4
    outcome = settle(setup.basis.strikes, result, price, daily)
    left, expected, realised, right = st.columns(4)
    left.metric("Deribit delivery price" if official else "Expiry price (proxy)", f"${price:,.2f}")
    expected.metric("Expected P&L before delivery", f"${result.expected_profit:,.2f}")
    realised.metric("Expiry P&L before delivery", f"${outcome.profit_before_delivery:,.2f}")
    right.metric("Net realised P&L" if official else "Estimated net P&L", f"${outcome.profit:,.2f}")
    if not official:
        st.caption(f"Using the Binance {coin}USDT close at expiry as a USD proxy. Update delivery prices under Archive → Options for official settlement.")
    st.caption(f"Estimated delivery fee {outcome.delivery_fee:,.2f} USD. "
               "Friday expiries use the standard fee, other days are assumed exempt. Forecasts and risk limits exclude this fee.")
    return outcome
