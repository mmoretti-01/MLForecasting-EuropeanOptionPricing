"""ML controls and walk-forward evaluation display."""

from datetime import timedelta

import streamlit as st

from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from data.providers.binance import DATA_FILE as CRYPTO_DATA_FILE
from data.providers.yahoo import DATA_FILE as STOCK_DATA_FILE
from ml.train_models import run_forecast, train_models
from ml.evaluation.volatility_comparison import compare_volatility_horizons

from heston_page import render_heston_forecasts
from common import scaled_progress, read_archive_info
from forecasting.configs import choose_config, save_controls
from forecasting.controls import forecast_controls
from forecasting.origin import evaluation_controls, forecast_origin
from forecasting.results import render_ml_results, render_volatility_comparison
from forecasting.storage import save_forecast
from forecasting.visuals import feature_horizon_diagram, walk_forward_diagram


def select_forecast_market(market):
    st.session_state["forecast_market"] = market


def forecast_market_cards():
    selected = st.session_state.get("forecast_market")
    st.subheader("Choose a market")
    crypto, stocks = st.columns(2)
    crypto.button(
        "Crypto",
        icon=":material/currency_bitcoin:",
        width="stretch",
        type="primary" if selected == "Crypto" else "secondary",
        on_click=select_forecast_market,
        args=("Crypto",),
        key="forecast_crypto",
    )
    stocks.button(
        "Stocks",
        icon=":material/candlestick_chart:",
        width="stretch",
        type="primary" if selected == "Stocks" else "secondary",
        on_click=select_forecast_market,
        args=("Stocks",),
        key="forecast_stocks",
    )
    return selected


def render_stored_result(saved):
    if saved is None:
        st.info("No forecast result yet. Configure and run a forecast first.")
        return
    st.subheader(f"{saved['ticker']} · {saved['task_label']}")
    if saved["task"] == "volatility_comparison":
        render_volatility_comparison(saved["results"])
    else:
        render_ml_results(saved["results"])


def render_forecasting_page():
    st.header("Forecasting")
    if st.session_state.forecast_view == "Results":
        render_stored_result(st.session_state.get("forecast_last_run"))
        return
    market = forecast_market_cards()
    if market is None:
        st.info("Choose Crypto or Stocks to see forecasting options.")
        return
    data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE
    if not data_file.exists():
        st.error(f"No saved {market.lower()} data. Open Archive and update it first.")
        return
    archive_info = read_archive_info(data_file)
    tickers = archive_info["tickers"]
    if not tickers or not archive_info["interval"]:
        st.warning("The archive needs tickers and a candle interval. Update it under Archive.")
        return

    target_column, task_column = st.columns(2)
    default_index = tickers.index("NVDA") if market == "Stocks" and "NVDA" in tickers else 0
    target_ticker = target_column.selectbox(
        "Target ticker", tickers, index=default_index, key=f"target_{market}", persist_state="page"
    )
    tasks = ("direction", "return", "volatility")
    if market == "Crypto":
        tasks += ("volatility_comparison", "kou_parameters", "heston")
    labels = {
        "volatility_comparison": "Realized volatility comparison",
        "kou_parameters": "Kou parameter estimates",
        "heston": "Heston",
    }
    task = task_column.selectbox(
        "Prediction target",
        tasks,
        format_func=lambda value: labels.get(value, value.title()),
        key=f"task_{market}",
        persist_state="page",
    )
    if task == "heston":
        return render_heston_forecasts(target_ticker, archive_info)
    reusable = task in ("return", "volatility")
    interval = archive_info["interval"]
    st.image(feature_horizon_diagram(), width="stretch")
    config = choose_config(target_ticker, task, interval) if reusable else None
    if config:
        minutes = interval_to_minutes(interval)
        origin_tab, evaluation_tab = st.tabs(("Horizon & origin", "Walk-forward"))
        evaluation_tab.image(walk_forward_diagram(), width="stretch")
        with origin_tab:
            origin, horizon = forecast_origin(target_ticker, archive_info, minutes, ui=origin_tab)
        with evaluation_tab:
            validation, ready = evaluation_controls(
                origin,
                archive_info,
                horizon,
                minutes,
                config.window,
                config.har_windows_days,
                task,
                config.validation,
                ui=evaluation_tab,
            )
        forecast, models, horizons = config.settings(horizon), config.models, {}
    else:
        forecast, validation, models, horizons, ready, origin = forecast_controls(market, target_ticker, task, archive_info)
        if reusable and models.names and forecast.features:
            save_controls(forecast, interval, validation, models)
    if "config_saved" in st.session_state:
        st.success(f"Saved {st.session_state.pop('config_saved')}. Select it under Forecast configuration in the sidebar.")
    if st.button("Run ML analysis", type="primary", disabled=not ready):
        progress_bar = st.progress(0, text="Starting ML analysis…")
        status = st.empty()
        report_model_progress = scaled_progress(progress_bar, status, 0.02, 0.99)
        try:
            with st.spinner("Running the model on saved market data…"):
                data = MarketData(data_file)
                if task == "volatility_comparison":
                    results = compare_volatility_horizons(
                        horizons, data, forecast, validation, models, progress_callback=report_model_progress
                    )
                elif config and not data.stocks:
                    expiry = origin + timedelta(minutes=minutes * horizon)
                    results = run_forecast(config, data, origin, expiry, report_model_progress)
                else:
                    results = train_models(
                        data, forecast, validation, models, progress_callback=report_model_progress, origin=origin
                    )
            scaled_progress(progress_bar, status, 0, 1)(1, "Complete")
            if task in ("return", "volatility", "kou_parameters"):
                save_forecast(task, results)
            st.session_state.forecast_last_run = {
                "task": task,
                "task_label": labels.get(task, task.title()),
                "ticker": target_ticker,
                "results": results,
            }
            st.session_state.forecast_view = "Results"
            st.rerun()
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"The ML analysis could not be completed: {error}")
