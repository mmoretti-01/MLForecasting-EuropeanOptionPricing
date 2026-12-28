"""Market selection for the FEM playground."""

import numpy as np
import pandas as pd
import streamlit as st
from requests import RequestException

from data.market_data import MarketData
from data.option_data import OptionData, OptionChain, REPLAY_MINUTES
from data.providers.binance import DATA_FILE, fetch_minute_close
from options.black_scholes import call_price
from portfolio.forecasts import LognormalForecast
from portfolio.fem import MarketQuotes, PayoffBasis
from .fem_forecast import saved_inputs


def entry_fee():
    return st.sidebar.number_input("Entry fee per call", min_value=0.0, value=0.0, step=0.01,
                                   help="USD per call on purchases and sales after netting by strike.")


@st.cache_data(show_spinner=False, max_entries=128)
def archived_close(ticker, entry, archive_modified):
    return MarketData(DATA_FILE).close_at(ticker, entry)


def entry_price(coin, entry):
    ticker = coin + "USDT"
    key = f"{ticker}_{entry}"
    saved = archived_close(ticker, entry, DATA_FILE.stat().st_mtime_ns) if DATA_FILE.exists() else None
    if saved is None:
        saved = st.session_state.get(key)
    if saved is None:
        st.sidebar.caption(f"No matching {ticker} close in the local archive.")
        if st.sidebar.button(f"Fetch {ticker} close", help="Request one completed minute from Binance. Kept in this session only."):
            try:
                saved = (entry, fetch_minute_close(ticker, entry))
                st.session_state[key] = saved
            except (RequestException, ValueError) as error:
                st.sidebar.warning(f"Could not retrieve the close. {error}")

    if saved is not None:
        timestamp, price = saved
        st.sidebar.caption(f"Binance {ticker} · {timestamp:%Y-%m-%d %H:%M} UTC · USD proxy assuming 1 USDT ≈ 1 USD.")
        if not st.sidebar.checkbox("Override spot price", key=f"override_{key}"):
            st.sidebar.metric("Entry spot (USD proxy)", f"{price:,.2f}")
            return price
    return st.sidebar.number_input(f"{coin} index at entry (USD)", min_value=0.01, value=None, key=f"index_{key}")


def historical_market():
    coin = st.sidebar.selectbox("Underlying", ("BTC", "ETH"))
    age = st.sidebar.number_input("Maximum quote age (minutes)", 1, REPLAY_MINUTES, 5)
    archive = OptionData(coin, age)
    dates = archive.timestamps
    if dates.empty:
        st.info(f"Save {coin} option snapshots in Archive first.")
        st.stop()

    entry = st.sidebar.selectbox("Observation (UTC)", dates[::-1], format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"))
    quotes = archive.snapshot(entry)
    if quotes.empty:
        st.warning("No contracts pass this quote age limit.")
        st.stop()

    def expiry_label(t):
        return f"{t:%Y-%m-%d %H:%M} · {(t - entry) / pd.Timedelta(days=1):g} days"

    expiry = st.sidebar.selectbox("Expiration (UTC)", sorted(quotes.expiration.unique()), format_func=expiry_label)
    chain = OptionChain(entry, expiry, quotes[quotes.expiration == expiry])
    basis = PayoffBasis.from_strikes(chain.strikes)
    saved = saved_inputs(coin + "USDT", entry, expiry)
    spot = entry_price(coin, entry)
    fee = entry_fee()
    st.caption(f"Deribit · {coin} calls · {entry:%Y-%m-%d %H:%M} → {expiry:%Y-%m-%d %H:%M} UTC · {len(chain.strikes)} strikes")
    if spot is None:
        st.info("Fetch the historical close or enter the USD index price in the sidebar.")
        with st.expander(f"Archived calls in {coin}", expanded=True):
            st.dataframe(chain.calls[["bid_amount", "bid_price", "ask_price", "ask_amount", "age_seconds"]])
        st.stop()
    step = st.sidebar.number_input("Call quantity increment", min_value=0.0001, value=0.1 if coin == "BTC" else 1.0,
                                   step=0.1, format="%.4f", key=f"lot_{coin}", help="Assumed order step for purchases and sales. Check the historical contract rules.")
    market = MarketQuotes.from_chain(chain, spot, fee, step)
    st.caption("USD entry costs and expiry P&L. Buys use the ask size and sales use the bid size. Missing sizes block that side. Quantities must match the selected increment.")
    years = chain.time_to_expiry / pd.Timedelta(days=365)
    implied = chain.forward_and_atm_iv()
    benchmark = LognormalForecast(*implied, years) if implied else None
    return basis, market, spot, benchmark, years, saved


def simulated_market():
    saved = saved_inputs()
    if saved:
        spot, years = saved.spot, saved.years
        st.sidebar.caption(f"Forecast spot {spot:,.2f} · {years * 365:g} days to expiration")
    else:
        spot = st.sidebar.number_input("Current spot", min_value=0.01, value=90000.0)
        years = st.sidebar.number_input("Days to expiration", min_value=1, max_value=730, value=30) / 365
    market_vol = st.sidebar.number_input("Implied volatility (% annual)", min_value=0.1, max_value=300.0, value=60.0, step=1.0) / 100
    st.sidebar.caption("Black–Scholes midpoints with zero interest.")
    fee = entry_fee()
    spread = st.sidebar.number_input("Full bid–ask spread (%)", min_value=0.0, max_value=200.0, value=0.0, step=0.1,
                                     help="A 2% spread places the bid 1% below midpoint and the ask 1% above.") / 100

    st.sidebar.subheader("Finite element basis")
    low = st.sidebar.number_input("Minimum strike", min_value=0.01, value=float(spot * 2 / 3) if saved else 60000.0)
    high = st.sidebar.number_input("Maximum strike", min_value=0.01, value=float(spot * 4 / 3) if saved else 120000.0)
    elements = st.sidebar.number_input("Elements", min_value=2, max_value=200, value=12)
    if low >= high:
        st.warning("Choose a maximum strike above the minimum.")
        st.stop()
    basis = PayoffBasis(low, high, elements)
    st.sidebar.caption(f"Element width {basis.h:,.2f} · {elements - 1} interior strikes. Changing the grid resets manual weights.")

    premiums = np.array([call_price(spot, strike, years, 0, market_vol) for strike in basis.strikes])
    step = st.sidebar.number_input("Call quantity increment", min_value=0.0, value=0.0, step=0.1, format="%.4f",
                                   help="A positive step uses trading limits. Zero allows continuous quantities and the L² method.")
    market = MarketQuotes(premiums, fee, spread, quantity_step=step)
    return basis, market, spot, LognormalForecast(spot, market_vol, years), years, saved
