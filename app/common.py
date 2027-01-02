"""Shared choices and small UI helpers for the Streamlit pages."""

import pandas as pd
import streamlit as st

from data.market_data import MarketData
from analysis.candle_features import OHLCV_FEATURES, TRADE_FEATURES


STOCK_TICKERS = (
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "ORCL",
    "PLTR",
    "NVDA",
    "AMD",
    "AVGO",
    "TSM",
    "ASML",
    "MU",
    "ANET",
    "DELL",
    "VRT",
    "ETN",
    "EQIX",
    "DLR",
    "CEG",
)
CRYPTO_TICKERS = (
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "TRXUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "LINKUSDT",
    "AVAXUSDT",
    "LTCUSDT",
    "BCHUSDT",
    "DOTUSDT",
)
PLOT_OPTIONS = ("Price", "Volatility", "Feature analysis")
ML_FEATURES = (
    "simple_return",
    "rolling_volatility",
    "past_positive_semivolatility",
    "past_negative_semivolatility",
    "past_signed_semivolatility",
)


def history_limit(market, interval):
    if market == "Crypto":
        return None
    if interval == "1m":
        return 7
    if interval in {"5m", "15m", "30m"}:
        return 60
    return 730


def read_archive_info(data_file, infer_interval=False):
    return _archive_info(data_file, infer_interval, data_file.stat().st_mtime_ns)


@st.cache_data(show_spinner=False, max_entries=8)
def _archive_info(data_file, infer_interval, modified_ns):
    """Cache metadata until the archive changes, without retaining candle arrays."""
    market = MarketData(data_file)
    timestamps = market.timestamp_strings
    interval = market.interval
    if infer_interval and not interval:
        interval = market.infer_interval()
    return {
        "stocks": market.stocks,
        "inferred": interval != market.interval,
        "candle_features": OHLCV_FEATURES + TRADE_FEATURES if "Trades" in market.information else OHLCV_FEATURES,
        "tickers": market.tickers,
        "interval": interval,
        "start": str(timestamps[0]),
        "end": str(timestamps[-1]),
        "rows": len(timestamps),
        "days": max(1, (pd.Timestamp(str(timestamps[-1])) - pd.Timestamp(str(timestamps[0]))).days),
    }


def scaled_progress(progress_bar, status, start, end):
    def update(fraction, message):
        fraction = max(0.0, min(1.0, fraction))
        value = start + (end - start) * fraction
        progress_bar.progress(int(value * 100), text=message)
        status.caption(f"{int(value * 100)}% · {message}")

    return update


def copy_widget_value(source_key, destination_key):
    st.session_state[destination_key] = st.session_state[source_key]


def slider_with_number(label, min_value, max_value, value, key, step=1, container=None):
    container = container or st
    if min_value == max_value:
        container.caption(f"{label} · {min_value}")
        return min_value
    slider_key = f"{key}_slider"
    number_key = f"{key}_number"
    current_value = st.session_state.get(number_key, st.session_state.get(key, value))
    current_value = max(min_value, min(max_value, current_value))
    st.session_state[slider_key] = current_value
    st.session_state[number_key] = current_value
    slider_column, number_column = container.columns((4, 1))
    slider_column.slider(
        label,
        min_value=min_value,
        max_value=max_value,
        step=step,
        key=slider_key,
        on_change=copy_widget_value,
        args=(slider_key, number_key),
    )
    number_column.number_input(
        label,
        min_value=min_value,
        max_value=max_value,
        step=step,
        key=number_key,
        on_change=copy_widget_value,
        args=(number_key, slider_key),
        label_visibility="collapsed",
    )
    st.session_state[key] = current_value
    return current_value
