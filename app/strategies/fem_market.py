"""Market selection for the FEM playground."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
from requests import RequestException

from data.market_data import MarketData
from data.option_data import OptionData, OptionChain, REPLAY_MINUTES
from data.providers.binance import DATA_FILE, fetch_minute_close
from options.black_scholes import call_price, put_price
from portfolio.forecasts import LognormalForecast
from portfolio.fem import MarketQuotes, PayoffBasis
from .trading_controls import historical_entry_fee, spot_entry_fee
from .fem_forecast import expiry_duration, forecast_sources, price_forecast


@dataclass
class MarketSetup:
    basis: PayoffBasis
    market: MarketQuotes
    spot: float
    forward: float | None
    benchmark: LognormalForecast | None
    forecast: LognormalForecast
    coin: str | None = None
    expiry: pd.Timestamp | None = None


def market_setup():
    coins = ("BTC", "ETH")
    available = [coin for coin in coins if not OptionData(coin).timestamps.empty]
    source = st.sidebar.radio("Market", ("Historical market", "Simulated market"), index=0 if available else 1)
    if source == "Historical market":
        return historical_market(available[0] if available else "BTC")
    return simulated_market()


def entry_fee():
    return st.sidebar.number_input("Entry fee per option", min_value=0.0, value=0.0, step=0.01,
                                   help="USD per option bought or sold after netting by strike. Exclude delivery fees here. Historical outcomes estimate those separately.")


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
            return price
    return st.sidebar.number_input(f"{coin} index at entry (USD)", min_value=0.01, value=None, key=f"index_{key}")


def historical_market(default_coin):
    coins = ("BTC", "ETH")
    coin = st.sidebar.selectbox("Underlying", coins, index=coins.index(default_coin))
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
        return f"{t:%Y-%m-%d %H:%M} · {expiry_duration((t - entry) / pd.Timedelta(days=1))}"

    expiry = st.sidebar.selectbox("Expiration (UTC)", sorted(quotes.expiration.unique()), format_func=expiry_label)
    chain = OptionChain(entry, expiry, quotes[quotes.expiration == expiry])
    basis = PayoffBasis.from_strikes(chain.strikes)
    spot = entry_price(coin, entry)
    st.caption(f"Deribit · {coin} calls and puts · {entry:%Y-%m-%d %H:%M} → {expiry:%Y-%m-%d %H:%M} UTC · {len(chain.strikes)} strikes")
    if spot is None:
        st.info("Fetch the historical close or enter the USD index price in the sidebar.")
        with st.expander(f"Archived calls in {coin}", expanded=True):
            st.dataframe(chain.calls[["bid_amount", "bid_price", "ask_price", "ask_amount", "age_seconds"]])
        st.stop()
    years = chain.time_to_expiry / pd.Timedelta(days=365)
    forward = chain.forward
    implied = chain.forward_and_atm_iv()
    benchmark = LognormalForecast(*implied, years) if implied else None
    choice = forecast_sources(coin + "USDT", entry, expiry, forward is not None, implied is not None)
    forecast = price_forecast(choice, spot, years, forward, benchmark.volatility if benchmark else None)

    st.sidebar.subheader("Execution")
    fee, rate = historical_entry_fee("fem", spot=spot)
    step = st.sidebar.number_input("Option quantity increment", min_value=0.0001, value=0.1 if coin == "BTC" else 1.0,
                                   step=0.1, format="%.4f", key=f"lot_{coin}", help="Assumed order step for purchases and sales. Check the historical contract rules.")
    market = MarketQuotes.from_chain(chain, spot, fee, step, rate, spot_entry_fee("fem"))
    return MarketSetup(basis, market, spot, forward, benchmark, forecast, coin, expiry)


def simulated_market():
    controls = st.sidebar.container()
    choice = forecast_sources()
    if choice.spot is None:
        spot = controls.number_input("Spot at entry (USD)", min_value=0.01, value=90000.0)
        years = controls.number_input("Days to expiration", min_value=1, max_value=730, value=30) / 365
    else:
        spot, years = choice.spot, choice.years
    market_vol = controls.number_input("Implied volatility (% annual)", min_value=0.1, max_value=300.0, value=60.0, step=1.0) / 100
    controls.caption("With zero interest and no dividends, the forward equals spot.")
    forecast = price_forecast(choice, spot, years, spot, market_vol)

    st.sidebar.subheader("Execution")
    fee = entry_fee()
    spread = st.sidebar.number_input("Full bid–ask spread (%)", min_value=0.0, max_value=200.0, value=0.0, step=0.1) / 100
    step = st.sidebar.number_input("Option quantity increment", min_value=0.0, value=0.0, step=0.1, format="%.4f",
                                   help="Zero allows fractional options. Spot quantities are continuous.")

    controls.markdown("**Strike grid**")
    low = controls.number_input("Minimum strike", min_value=0.01, value=float(spot * 2 / 3) if choice.spot is not None else 60000.0)
    high = controls.number_input("Maximum strike", min_value=0.01, value=float(spot * 4 / 3) if choice.spot is not None else 120000.0)
    elements = controls.number_input("Elements", min_value=2, max_value=200, value=12)
    if low >= high:
        st.warning("Choose a maximum strike above the minimum.")
        st.stop()
    basis = PayoffBasis(low, high, elements)
    controls.caption(f"Element width {basis.h:,.2f} · {elements - 1} interior strikes.")

    premiums = np.array([call_price(spot, strike, years, 0, market_vol) for strike in basis.strikes])
    puts = np.array([put_price(spot, strike, years, 0, market_vol) for strike in basis.strikes])
    market = MarketQuotes.simulated(premiums, puts, spot, fee, spread, quantity_step=step, spot_fee_rate=spot_entry_fee("fem"))
    return MarketSetup(basis, market, spot, spot, LognormalForecast(spot, market_vol, years), forecast)
