"""Controls for building and updating the local stock and crypto archives."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import streamlit as st

from option_archive import render_option_archive
from common import CRYPTO_TICKERS, STOCK_TICKERS, history_limit, read_archive_info, scaled_progress
from data.archive.settings import save_archive_settings, settings_for
from data.providers.binance import DATA_FILE as CRYPTO_DATA_FILE, update_crypto_price_array
from data.providers.yahoo import DATA_FILE as STOCK_DATA_FILE, update_price_array


DEFAULT_CRYPTO_TICKERS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
DEFAULT_STOCK_TICKERS = ("NVDA", "AMD", "AVGO")


def render_archive_page():
    st.header("Market data archive")
    st.caption("Choose what to keep locally. Plot and ML pages read this archive without downloading data.")
    market = st.selectbox("Market", ("Crypto", "Stocks", "Options"), key="archive_market")
    if market == "Options":
        return render_option_archive()
    defaults = settings_for(
        market,
        DEFAULT_CRYPTO_TICKERS if market == "Crypto" else DEFAULT_STOCK_TICKERS,
        100 if market == "Crypto" else 6,
        "1m",
    )
    available_tickers = CRYPTO_TICKERS if market == "Crypto" else STOCK_TICKERS
    selected_defaults = [ticker for ticker in defaults["tickers"] if ticker in available_tickers]
    if not selected_defaults:
        selected_defaults = [available_tickers[0]]
    tickers = st.multiselect("Tickers to archive", available_tickers, default=selected_defaults, key=f"archive_tickers_{market}")
    interval_options = ("1m", "5m", "15m", "30m", "1h", "1d")
    interval = st.selectbox("Bar interval", interval_options, index=interval_options.index(defaults["interval"]) if defaults["interval"] in interval_options else 0, key=f"archive_interval_{market}")
    max_days = history_limit(market, interval)
    saved_days = int(defaults["days"])
    value = min(saved_days, max_days) if max_days else saved_days
    days = st.number_input("History to keep (days)", min_value=1, max_value=max_days, value=value, step=1,
                           key=f"archive_days_{market}_{interval}")
    if market == "Crypto":
        st.caption("Enter any number of days. Available history depends on when each pair started trading.")
    if market == "Stocks" and interval == "1m":
        st.caption("Yahoo Finance only makes about 7 days of one-minute history available.")
    st.caption(f"This archive will contain {len(tickers)} ticker(s), {interval} bars, and up to {days} days of history.")

    archive_file = CRYPTO_DATA_FILE if market == "Crypto" else STOCK_DATA_FILE
    if archive_file.exists():
        info = read_archive_info(archive_file)
        st.caption(f"Current saved archive: {info['start'][:10]} to {info['end'][:10]} · {len(info['tickers'])} ticker(s) · {info['interval']}")
    else:
        st.caption("No archive exists yet for this market.")

    if st.button("Save settings and update archive", type="primary", disabled=not tickers):
        log = StringIO()
        progress_bar = st.progress(0, text="Starting archive update…")
        status = st.empty()
        report_progress = scaled_progress(progress_bar, status, 0, 0.98)
        try:
            update_function = update_crypto_price_array if market == "Crypto" else update_price_array
            with st.spinner(f"Updating {market.lower()} archive…"), redirect_stdout(log), redirect_stderr(log):
                update_function(tickers=tuple(tickers), days=days, interval=interval, output=archive_file, progress_callback=report_progress)
            save_archive_settings(market, tickers, days, interval)
            report_progress(1, "Archive updated")
            st.success("Archive settings saved and market data updated.")
            info = read_archive_info(archive_file)
            st.write(f"Saved {info['rows']:,} timestamps from {info['start'][:10]} through {info['end'][:10]}.")
        except Exception as error:
            st.error(f"The archive could not be updated: {error}")
        output = log.getvalue().strip()
        if output:
            with st.expander("Fetch output"):
                st.code(output)
