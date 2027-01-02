"""Run saved configurations for one historical option chain."""

import streamlit as st

from data.market_data import MarketData
from data.providers.binance import DATA_FILE
from ml.config import load_configs
from ml.train_models import predict_selected


def configured_predictions(tasks, ticker, entry, expiry, ui=st):
    if not tasks:
        return {}
    if not DATA_FILE.exists():
        raise ValueError("Save the crypto spot archive before running a configuration.")
    market = MarketData(DATA_FILE)
    try:
        configs = load_configs()
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Could not read forecast configurations. {error}") from error

    selected = {}
    for task in tasks:
        choices = {c.name: c for c in configs if (c.ticker, c.task, c.interval) == (ticker, task, market.interval)}
        if not choices:
            raise ValueError(f"Save a {task} configuration for {ticker} at {market.interval} in Forecasting first.")
        name = ui.selectbox(f"{task.title()} configuration", list(choices),
                            key=f"fem_config_{ticker}_{task}", persist_state="page")
        selected[task] = choices[name]
        ui.caption(f"{market.interval} · {choices[name].selected_model.replace('_', ' ').title()}")

    # Retain only the selected predictions, never the realised outcomes.
    version = DATA_FILE.stat().st_mtime_ns
    run = ui.button("Run forecast", type="primary")
    values = {}
    for task, config in selected.items():
        key = f"fem_prediction_{task}"
        signature = (config, entry, expiry, version)
        if run:
            with st.spinner(f"Fitting the {task} model…"):
                value = predict_selected(config, market, entry, expiry)
                st.session_state[key] = (signature, float(value))
        previous, value = st.session_state.get(key, (None, None))
        if previous != signature:
            st.info("Click Run forecast to evaluate the selected configuration for this chain.")
            st.stop()
        values[task] = value
    return values
