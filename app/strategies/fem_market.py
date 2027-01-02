"""Market inputs for the FEM optimizer."""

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


def market_setup(ui=st):
    if st.session_state.fem_market_source == "Historical market":
        default = next((coin for coin in ("BTC", "ETH") if not OptionData(coin).timestamps.empty), "BTC")
        return historical_market(default, ui=ui)
    return simulated_market(ui=ui)


def entry_fee(ui=st):
    return ui.number_input(
        "Entry fee per option",
        min_value=0.0,
        value=0.0,
        step=0.01,
        key="sim_fee",
        persist_state="page",
        help="USD per option bought or sold after netting by strike. Historical delivery charges are estimated separately.",
    )


@st.cache_data(show_spinner=False, max_entries=128)
def archived_close(ticker, entry, archive_modified):
    return MarketData(DATA_FILE).close_at(ticker, entry)


def entry_price(coin, entry, ui=st):
    ticker = coin + "USDT"
    key = f"{ticker}_{entry}"
    saved = archived_close(ticker, entry, DATA_FILE.stat().st_mtime_ns) if DATA_FILE.exists() else None
    if saved is None:
        saved = st.session_state.get(key)
    if saved is None:
        if ui.button(f"Fetch {ticker} close", help="Request one completed minute from Binance. Kept in this session only."):
            try:
                saved = (entry, fetch_minute_close(ticker, entry))
                st.session_state[key] = saved
            except (RequestException, ValueError) as error:
                ui.warning(f"Could not retrieve the close. {error}")

    if saved is not None:
        _, price = saved
        if not ui.checkbox("Override spot price", key=f"override_{key}", persist_state="page"):
            return price
    return ui.number_input(
        f"{coin} index at entry (USD)", min_value=0.01, value=None, key=f"index_{key}", persist_state="page"
    )


def historical_market(default_coin, ui=st):
    market_tab, forecast_tab, execution_tab = ui.tabs(("Market", "Forecast", "Execution"))
    with market_tab:
        coins = ("BTC", "ETH")
        coin = ui.selectbox("Underlying", coins, index=coins.index(default_coin), key="fem_coin", persist_state="page")
        age = ui.number_input("Maximum quote age (minutes)", 1, REPLAY_MINUTES, 5, key="fem_age", persist_state="page")
        archive = OptionData(coin, age)
        dates = archive.timestamps
        if dates.empty:
            st.info(f"Save {coin} option snapshots in Archive first.")
            st.stop()
        entry = ui.selectbox(
            "Observation (UTC)",
            dates[::-1],
            format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"),
            key=f"fem_entry_{coin}",
            persist_state="page",
        )
        quotes = archive.snapshot(entry)
        if quotes.empty:
            st.warning("No contracts pass this quote age limit.")
            st.stop()

        def expiry_label(t):
            return expiry_duration((t - entry) / pd.Timedelta(days=1))

        expiry = ui.selectbox(
            "Time to expiry",
            sorted(quotes.expiration.unique()),
            format_func=expiry_label,
            key=f"fem_expiry_{coin}",
            persist_state="page",
        )
        chain = OptionChain(entry, expiry, quotes[quotes.expiration == expiry])
        basis = PayoffBasis.from_chain(chain)
        spot = entry_price(coin, entry, ui=ui)
        st.caption(
            f"Deribit · {coin} calls and puts · {expiry_duration((expiry - entry) / pd.Timedelta(days=1))} to expiry · {len(chain.strikes)} strikes"
        )
        if spot is None:
            st.info("Fetch the historical close or enter the USD index price in this section.")
            with st.expander(f"Archived calls in {coin}", expanded=True):
                st.dataframe(chain.calls[["bid_amount", "bid_price", "ask_price", "ask_amount", "age_seconds"]])
            st.stop()

    years = chain.time_to_expiry / pd.Timedelta(days=365)
    forward = chain.forward
    implied = chain.forward_and_atm_iv()
    benchmark = LognormalForecast(*implied, years) if implied else None
    with forecast_tab:
        choice = forecast_sources(coin + "USDT", entry, expiry, forward is not None, implied is not None, ui=ui)
        forecast = price_forecast(choice, spot, years, forward, benchmark.volatility if benchmark else None, ui=ui)
    with execution_tab:
        fee, rate = historical_entry_fee("fem", spot=spot, ui=ui)
        step = ui.number_input(
            "Option quantity increment",
            min_value=0.0001,
            value=0.1 if coin == "BTC" else 1.0,
            step=0.1,
            format="%.4f",
            key=f"lot_{coin}",
            persist_state="page",
            help="Assumed order step for purchases and sales. Check the historical contract rules.",
        )
        spot_fee = spot_entry_fee("fem", ui=ui)
    market = MarketQuotes.from_chain(chain, spot, fee, step, rate, spot_fee)
    return MarketSetup(basis, market, spot, forward, benchmark, forecast, coin, expiry)


def simulated_market(ui=st):
    market_tab, forecast_tab, execution_tab = ui.tabs(("Market", "Forecast", "Execution"))
    with forecast_tab:
        choice = forecast_sources(ui=ui)
    with market_tab:
        if choice.spot is None:
            spot = ui.number_input(
                "Spot at entry (USD)", min_value=0.01, value=90000.0, key="sim_spot", persist_state="page"
            )
            years = (
                ui.number_input(
                    "Days to expiration", min_value=1, max_value=730, value=30, key="sim_days", persist_state="page"
                )
                / 365
            )
        else:
            spot, years = choice.spot, choice.years
        market_vol = (
            ui.number_input(
                "Implied volatility (% annual)",
                min_value=0.1,
                max_value=300.0,
                value=60.0,
                step=1.0,
                key="sim_iv",
                persist_state="page",
            )
            / 100
        )
        ui.caption("With zero interest and no dividends, the forward equals spot.")
        ui.markdown("**Strike grid**")
        grid_spot = choice.spot if choice.spot is not None else 90000.0
        low = ui.number_input(
            "Minimum strike",
            min_value=0.01,
            value=float(grid_spot * 2 / 3),
            key=f"sim_low_{grid_spot}",
            persist_state="page",
        )
        high = ui.number_input(
            "Maximum strike",
            min_value=0.01,
            value=float(grid_spot * 4 / 3),
            key=f"sim_high_{grid_spot}",
            persist_state="page",
        )
        elements = ui.number_input(
            "Elements", min_value=2, max_value=200, value=12, key="sim_elements", persist_state="page"
        )
        if low >= high:
            st.warning("Choose a maximum strike above the minimum.")
            st.stop()
        basis = PayoffBasis(low, high, elements)
        ui.caption(f"Element width {basis.h:,.2f} · {elements - 1} interior strikes.")
    with forecast_tab:
        forecast = price_forecast(choice, spot, years, spot, market_vol, ui=ui)
    with execution_tab:
        fee = entry_fee(ui=ui)
        spread = (
            ui.number_input(
                "Full bid–ask spread (%)",
                min_value=0.0,
                max_value=200.0,
                value=0.0,
                step=0.1,
                key="sim_spread",
                persist_state="page",
            )
            / 100
        )
        step = ui.number_input(
            "Option quantity increment",
            min_value=0.0,
            value=0.0,
            step=0.1,
            format="%.4f",
            key="sim_step",
            persist_state="page",
            help="Zero allows fractional options. Spot quantities are continuous.",
        )
        spot_fee = spot_entry_fee("fem", ui=ui)

    premiums = np.array([call_price(spot, strike, years, 0, market_vol) for strike in basis.strikes])
    puts = np.array([put_price(spot, strike, years, 0, market_vol) for strike in basis.strikes])
    market = MarketQuotes.simulated(premiums, puts, spot, fee, spread, quantity_step=step, spot_fee_rate=spot_fee)
    return MarketSetup(basis, market, spot, spot, LognormalForecast(spot, market_vol, years), forecast)
