"""Forecast models, input features and walk-forward settings."""

import math

import streamlit as st

from common import ML_FEATURES, slider_with_number
from data.time_utils import bars_to_days, days_to_bars, interval_to_minutes
from ml.settings import ForecastSettings, ModelSettings, ValidationSettings


MODELS_BY_TASK = {
    "direction": {"Logistic regression": "logistic_regression", "Decision tree": "decision_tree"},
    "return": {"Linear regression": "linear_regression", "Decision tree": "decision_tree", "Random forest": "random_forest", "Gradient boosting": "gradient_boosting"},
    "volatility": {"Linear regression": "linear_regression", "Decision tree": "decision_tree", "Random forest": "random_forest", "Gradient boosting": "gradient_boosting"},
    "kou_parameters": {"Linear regression": "linear_regression", "Decision tree": "decision_tree", "Random forest": "random_forest"},
}


def kou_controls(interval_minutes, window_days, horizon_days):
    minutes = [interval_minutes] + [m for m in (5, 15, 30, 60) if m > interval_minutes and m % interval_minutes == 0]
    sampling = st.selectbox("Kou return interval (minutes)", minutes)
    st.caption(f"Predict the {window_days}-day estimate ending {horizon_days} day(s) ahead. Each prediction uses the five current pricing parameters.")
    return sampling // interval_minutes


def forecast_controls(market, target_ticker, task, archive_info):
    tickers = archive_info["tickers"]
    horizons = {}
    interval = archive_info["interval"]
    interval_minutes = interval_to_minutes(interval)
    bars_per_day = days_to_bars(1, interval_minutes)
    model_task = "volatility" if task == "volatility_comparison" else task
    with st.sidebar.expander("Models and input features", expanded=True):
        model_options = dict(MODELS_BY_TASK[model_task])
        if market == "Stocks":
            model_options.pop("HAR-RV benchmark", None)
        model_labels = st.multiselect("Models", tuple(model_options), default=("Decision tree",))
        model_names = tuple(model_options[label] for label in model_labels)
        tree_max_depth = slider_with_number("Tree max depth", min_value=1, max_value=10, value=3, key="tree_max_depth")
        if task == "volatility_comparison":
            st.caption("Persistence, EWMA, GARCH, and HAR-RV are included automatically. Select the ML models to add.")
        har_windows_days = (1, 7, 30) if task == "volatility_comparison" else (st.multiselect("HAR-RV windows (calendar days)", tuple(range(1, 91)), default=(1, 7, 30)) if task == "volatility" and market == "Crypto" else ())
        if har_windows_days and task == "volatility":
            st.caption("For a standard next-day HAR-RV forecast, choose 1-hour bars and a 24-bar horizon.")
        har_input_features = tuple(f"har_rv_{days}d" for days in har_windows_days) if task in {"volatility", "volatility_comparison"} and market == "Crypto" else ()
        available_features = (*ML_FEATURES, *archive_info["candle_features"], *har_input_features, *(f"correlation_{ticker.lower()}" for ticker in tickers if ticker != target_ticker))
        default_features = ("simple_return", "rolling_volatility", *har_input_features)
        if task == "kou_parameters":
            selected_features = ()
            st.caption("The models forecast the five pricing parameters. Drift is fitted only during estimation.")
        elif task == "volatility_comparison":
            horizon_minutes = {"1h": 60, "6h": 360, "24h": 1440, "7d": 10080}
            available_horizons = {label: duration // interval_minutes for label, duration in horizon_minutes.items() if duration >= interval_minutes and duration % interval_minutes == 0}
            selected_horizon_labels = st.multiselect("Forecast horizons", tuple(available_horizons), default=tuple(available_horizons))
            horizons = {label: available_horizons[label] for label in selected_horizon_labels}
            horizon = max(horizons.values(), default=1)
            horizon_days = max(1, math.ceil(bars_to_days(horizon, interval_minutes)))
            selected_features = st.multiselect("Input features", available_features, default=default_features)
        else:
            selected_features = st.multiselect("Input features", available_features, default=default_features)
        if har_input_features:
            st.caption("Selected HAR-RV windows are available as trailing input features; the HAR-RV benchmark is evaluated separately.")
    with st.sidebar.expander("Data range", expanded=True):
        days = archive_info["days"]
        st.caption(f"Using saved archive: {archive_info['start'][:10]} to {archive_info['end'][:10]} · {len(tickers)} ticker(s) · change it on the Archive page.")
        kou_window_days = 30
        kou_sample_bars = 1
        if task == "kou_parameters":
            maximum_kou_window_days = max(7, min(90, days - 2))
            kou_window_days = slider_with_number("Kou input history (days)", min_value=7, max_value=maximum_kou_window_days, value=min(30, maximum_kou_window_days), key="kou_estimation_window_days")
            horizon_days = slider_with_number("Parameter forecast horizon (days)", min_value=1, max_value=max(1, min(30, days // 3)), value=1, key="kou_horizon_days")
            horizon = horizon_days * bars_per_day
            kou_sample_bars = kou_controls(interval_minutes, kou_window_days, horizon_days)
        else:
            if task == "volatility_comparison":
                maximum_horizon = 7 * bars_per_day
            else:
                weekly_limit = task == "volatility" or (task == "return" and market == "Crypto")
                maximum_horizon = 7 * bars_per_day if weekly_limit else 1440
                horizon = slider_with_number("Prediction horizon (bars)", min_value=1, max_value=maximum_horizon, value=min(60, maximum_horizon), key="prediction_horizon")
                horizon_days = max(1, math.ceil(horizon / bars_per_day))
        if task in {"volatility", "volatility_comparison"}:
            st.caption(f"Maximum: 7 days ({maximum_horizon:,} bars at {interval}). Current horizon: about {horizon / bars_per_day:.2f} days.")
        minimum_block_days = horizon_days + 1 if task in {"volatility", "volatility_comparison", "kou_parameters"} else horizon_days
        default_block_days = max(7, horizon_days + 7) if task in {"volatility", "volatility_comparison", "kou_parameters"} else (1 if market == "Stocks" else 7)
        minimum_train_days = kou_window_days + horizon_days + 7 if task == "kou_parameters" else (3 if market == "Stocks" else 14)
        minimum_train_days += max(har_windows_days, default=1) if har_windows_days else 0
        if market == "Stocks":
            st.caption(f"Walk-forward setup needs about {minimum_train_days + 2 * default_block_days + 14} history days for its current defaults.")
    volatility_window = 30
    if task != "kou_parameters":
        with st.sidebar.expander("Feature window", expanded=True):
            volatility_window = slider_with_number("Shared lookback (bars)", min_value=2, max_value=500, value=30, key="volatility_window")
            st.caption("Rolling features use completed candles. Relative features compare the latest candle with the previous window.")
    with st.sidebar.expander("Walk-forward evaluation", expanded=True):
        maximum_test_days = max(minimum_block_days, min(90, days - minimum_train_days - minimum_block_days))
        test_days = slider_with_number("Test period (days)", min_value=minimum_block_days, max_value=maximum_test_days, value=min(default_block_days, maximum_test_days), key="validation_test_days")
        maximum_final_test_days = max(minimum_block_days, min(90, days - minimum_train_days - test_days))
        final_test_days = slider_with_number("Final test period (days)", min_value=minimum_block_days, max_value=maximum_final_test_days, value=min(max(default_block_days, test_days), maximum_final_test_days), key="final_test_days")
        maximum_validation_folds = (days - minimum_train_days - final_test_days) // test_days
        validation_folds = slider_with_number("Validation folds", min_value=1, max_value=max(1, min(10, maximum_validation_folds)), value=min(1 if market == "Stocks" else 2, max(1, maximum_validation_folds)), key="validation_folds")
        has_enough_history = maximum_validation_folds >= 1
        if not has_enough_history:
            st.warning(f"Choose shorter test periods or fetch more data; this setup needs at least {minimum_train_days} training days plus one validation and one final test period.")

    forecast = ForecastSettings(target_ticker, model_task, horizon, volatility_window, tuple(selected_features), tuple(har_windows_days), kou_window_days=kou_window_days, kou_sample_bars=kou_sample_bars)
    validation = ValidationSettings(test_days, validation_folds, final_test_days)
    models = ModelSettings(model_names, tree_max_depth)
    ready = has_enough_history and model_names and (selected_features or task == "kou_parameters")
    if task == "volatility_comparison" and not horizons:
        ready = False
    return forecast, validation, models, horizons, bool(ready)
