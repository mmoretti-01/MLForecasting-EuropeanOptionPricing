"""Plot controls and plot execution."""

import streamlit as st

from plots import compare_stocks, plot_features, plot_stock, plot_volatility
from common import ML_FEATURES, PLOT_OPTIONS, slider_with_number
from periods import PERIODS, period_dates


def render_plot_page(data_file, archive_info):
    tickers = archive_info["tickers"]
    stocks = archive_info["stocks"]
    with st.sidebar.expander("Plot setup", expanded=True):
        kind = st.selectbox("Plot", PLOT_OPTIONS)
        default_index = tickers.index("NVDA") if stocks and "NVDA" in tickers else 0
        ticker = st.selectbox("Ticker", tickers, index=default_index)
        period = st.selectbox("Period", tuple(PERIODS), index=1)
        dates = period_dates(period, archive_info["end"])
        second_ticker = None
        if kind == "Price" and len(tickers) > 1:
            if st.checkbox("Compare two tickers"):
                second_ticker = st.selectbox("Second ticker", [item for item in tickers if item != ticker])

        window = 30
        if kind == "Volatility":
            window = slider_with_number("Rolling window (bars)", 2, 500, 30, "plot_window")
        elif kind == "Feature analysis":
            window = slider_with_number("Feature lookback (bars)", 2, 500, 30, "feature_plot_window")

    if kind == "Feature analysis":
        options = tuple(dict.fromkeys((*archive_info["candle_features"], *ML_FEATURES)))
        defaults = [
            name for name in ("rolling_volatility", "parkinson_volatility", "garman_klass_volatility") if name in options
        ]
        features = st.multiselect("Features to compare", options, default=defaults)
        reference = st.selectbox("Compare against", ("None", "Price", "Volatility"))
        normalise = st.checkbox(
            "Normalise features (z-scores)",
            help="Use each feature's mean and standard deviation over the displayed period. The reference retains its original units.",
        )
        if len(features) < (1 if reference != "None" else 2):
            st.info("Select at least one feature with a reference, or two features without one.")
            return

    if not st.button("Run plot", type="primary"):
        return
    plot_options = dict(data_file=data_file, compress_gaps=stocks, dates=dates)
    interval = archive_info["interval"]
    try:
        with st.spinner("Creating plot from saved market data…"):
            if kind == "Price":
                if second_ticker:
                    plot_file = compare_stocks((ticker, second_ticker), **plot_options)
                else:
                    plot_file = plot_stock(ticker, **plot_options)
            elif kind == "Volatility":
                plot_file = plot_volatility(ticker, window, interval, show_semivolatility=False, **plot_options)
            else:
                mode = "Comparison" if reference == "None" else f"Against {reference.lower()}"
                plot_file = plot_features(ticker, features, mode, window, interval, normalise=normalise, **plot_options)
        st.image(str(plot_file), caption=plot_file.name, width="stretch")
    except (OSError, ValueError) as error:
        st.error(f"The plot could not be completed. {error}")
