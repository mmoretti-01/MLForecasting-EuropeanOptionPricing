"""Run saved configurations for one historical option chain."""

import streamlit as st

from data.market_data import MarketData
from data.providers.binance import DATA_FILE
from ml.config import load_configs
from ml.train_models import run_forecast


def configured_predictions(tasks, ticker, entry, expiry):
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
        name = st.sidebar.selectbox(f"{task.title()} configuration", list(choices))
        selected[task] = choices[name]
        st.sidebar.caption(f"{market.interval} · {choices[name].selected_model.replace('_', ' ').title()}")

    # Retain only the selected predictions, never the realised outcomes.
    version = DATA_FILE.stat().st_mtime_ns
    run = st.sidebar.button("Run forecast", type="primary")
    values = {}
    for task, config in selected.items():
        key = f"fem_prediction_{task}"
        signature = (config, entry, expiry, version)
        if run:
            with st.spinner(f"Evaluating and refitting the {task} model…"):
                result = run_forecast(config, market, entry, expiry, include_actual=False)
                if config.selected_model not in result.latest_forecast.predictions:
                    raise ValueError(f"{config.selected_model.upper()} produced no valid forecast. Check convergence in Forecasting.")
                value = result.latest_forecast.predictions[config.selected_model]
                st.session_state[key] = (signature, float(value))
        previous, value = st.session_state.get(key, (None, None))
        if previous != signature:
            st.info("Click Run forecast in the sidebar to evaluate the selected configuration for this chain.")
            st.stop()
        values[task] = value
    return values
