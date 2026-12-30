"""ML controls and walk-forward evaluation display."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from io import StringIO

import streamlit as st

from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from data.providers.binance import DATA_FILE as CRYPTO_DATA_FILE
from data.providers.yahoo import DATA_FILE as STOCK_DATA_FILE
from ml.train_models import run_forecast, train_models
from ml.evaluation.volatility_comparison import compare_volatility_horizons

from heston_page import render_heston_forecasts
from common import scaled_progress
from forecasting.configs import choose_config, save_controls
from forecasting.controls import forecast_controls
from forecasting.origin import evaluation_controls, forecast_origin
from forecasting.results import render_ml_results, render_volatility_comparison
from forecasting.storage import save_forecast


def render_forecasting_page(market, tickers, archive_info):
    with st.sidebar.expander("Prediction", expanded=True):
        default_index = tickers.index("NVDA") if market == "Stocks" and "NVDA" in tickers else 0
        target_ticker = st.selectbox("Target ticker", tickers, index=default_index)
        tasks = ("direction", "return", "volatility", "volatility_comparison", "kou_parameters", "heston") if market == "Crypto" else ("direction", "return", "volatility")
        labels = {"volatility_comparison": "Realized volatility comparison", "kou_parameters": "Kou parameter estimates", "heston": "Heston"}
        task = st.selectbox("Prediction target", tasks, format_func=lambda value: labels.get(value, value.title()))
    if task == "heston":
        return render_heston_forecasts(target_ticker, archive_info)
    reusable = task in ("return", "volatility")
    interval = archive_info["interval"]
    config = choose_config(target_ticker, task, interval) if reusable else None
    if config:
        minutes = interval_to_minutes(interval)
        with st.sidebar.expander("Data range", expanded=True):
            origin, horizon = forecast_origin(target_ticker, archive_info, minutes)
        with st.sidebar.expander("Walk-forward evaluation", expanded=True):
            validation, ready = evaluation_controls(origin, archive_info, horizon, minutes, config.window,
                                                    config.har_windows_days, task, config.validation)
        forecast, models, horizons = config.settings(horizon), config.models, {}
    else:
        forecast, validation, models, horizons, ready, origin = forecast_controls(market, target_ticker, task, archive_info)
        if reusable and models.names and forecast.features:
            save_controls(forecast, interval, validation, models)
    if "config_saved" in st.session_state:
        st.success(f"Saved {st.session_state.pop('config_saved')}. Select it under Forecast configuration in the sidebar.")
    comparison_signature = (forecast, validation, models, archive_info["interval"], archive_info["end"], archive_info["rows"], tuple(horizons.items()))
    if st.button("Run ML analysis", type="primary", disabled=not ready):
        data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE
        log = StringIO()
        progress_bar = st.progress(0, text="Starting ML analysis…")
        status = st.empty()
        report_model_progress = scaled_progress(progress_bar, status, 0.02, 0.99)
        try:
            with st.spinner("Running the model on saved market data…"), redirect_stdout(log), redirect_stderr(log):
                data = MarketData(data_file)
                if task == "volatility_comparison":
                    results = compare_volatility_horizons(horizons, data, forecast, validation, models, progress_callback=report_model_progress)
                elif config and not data.stocks:
                    expiry = origin + timedelta(minutes=minutes * horizon)
                    results = run_forecast(config, data, origin, expiry, report_model_progress)
                else:
                    results = train_models(data, forecast, validation, models, progress_callback=report_model_progress, origin=origin)
            st.success("ML analysis complete")
            scaled_progress(progress_bar, status, 0, 1)(1, "Complete")
            if task == "volatility_comparison":
                st.session_state["volatility_comparison_runs"] = results
                st.session_state["volatility_comparison_signature"] = comparison_signature
            else:
                if task in ("return", "volatility", "kou_parameters"):
                    save_forecast(task, results)
                    destination = {"return": "FEM Playground", "volatility": "FEM Playground and Option pricing", "kou_parameters": "Option pricing"}
                    st.caption(f"Saved {target_ticker} for {destination[task]} in this session.")
                render_ml_results(results)
        except Exception as error:
            st.error(f"The ML analysis could not be completed: {error}")
        output = log.getvalue().strip()
        if output:
            with st.expander("Raw Python output"):
                st.code(output)

    if task == "volatility_comparison":
        saved_signature = st.session_state.get("volatility_comparison_signature")
        saved_results = st.session_state.get("volatility_comparison_runs")
        if saved_results and saved_signature == comparison_signature:
            render_volatility_comparison(saved_results)
        elif saved_results:
            st.info("The saved comparison used different settings. Run the analysis again to update the table.")
