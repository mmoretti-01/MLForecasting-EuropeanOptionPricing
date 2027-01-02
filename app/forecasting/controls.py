"""Forecast models, input features and walk-forward settings."""

import math

import streamlit as st

from forecasting.visuals import walk_forward_diagram
from forecasting.origin import evaluation_controls, forecast_origin
from common import ML_FEATURES, slider_with_number
from data.time_utils import bars_to_days, days_to_bars, interval_to_minutes
from ml.settings import ForecastSettings, ModelSettings, ValidationSettings


MODEL_BUTTON_ICONS = {
    "Logistic regression": "🧭",
    "Linear regression": "📈",
    "Decision tree": "🌳",
    "Random forest": "🌲",
    "Gradient boosting": "⚡",
}


WINDOWED_FEATURES = {
    "rolling_volatility",
    "past_positive_semivolatility",
    "past_negative_semivolatility",
    "past_signed_semivolatility",
    "relative_volume",
    "parkinson_volatility",
    "garman_klass_volatility",
    "relative_trade_count",
    "relative_average_trade_size",
    "rolling_trade_imbalance",
    "amihud_illiquidity",
}


def needs_feature_window(feature):
    return feature in WINDOWED_FEATURES or feature.startswith("correlation_")


def toggle_model_selection(state_key, model, available):
    selected = set(st.session_state[state_key])
    if model in selected:
        selected.remove(model)
    else:
        selected.add(model)
    st.session_state[state_key] = [name for name in available if name in selected]


TREE_MODELS = {"Decision tree": "decision_tree", "Random forest": "random_forest"}
REGRESSORS = {"Linear regression": "linear_regression", **TREE_MODELS}
MODELS_BY_TASK = {
    "direction": {"Logistic regression": "logistic_regression", **TREE_MODELS, "Gradient boosting": "gradient_boosting"},
    "return": {**REGRESSORS, "Gradient boosting": "gradient_boosting"},
    "volatility": {**REGRESSORS, "Gradient boosting": "gradient_boosting"},
    "kou_parameters": REGRESSORS,
}


def kou_controls(interval_minutes, window_days, horizon_days, ui=st):
    minutes = [interval_minutes] + [m for m in (5, 15, 30, 60) if m > interval_minutes and m % interval_minutes == 0]
    sampling = ui.selectbox("Kou return interval (minutes)", minutes, key="kou_interval", persist_state="page")
    ui.caption(
        f"Predict the {window_days}-day estimate ending {horizon_days} day(s) ahead. Each prediction uses the five current pricing parameters."
    )
    return sampling // interval_minutes


def model_controls(market, task, model_options, model_section):
    available_models = tuple(model_options)
    selection_key = f"forecast_models_{market}_{task}"
    selected_models = st.session_state.setdefault(selection_key, ["Decision tree"])
    model_columns = model_section.columns(2)
    for index, label in enumerate(available_models):
        model_columns[index % 2].button(
            f"{MODEL_BUTTON_ICONS.get(label, '🤖')}  {label}",
            width="stretch",
            type="primary" if label in selected_models else "secondary",
            on_click=toggle_model_selection,
            args=(selection_key, label, available_models),
            key=f"forecast_model_{market}_{task}_{model_options[label]}",
        )
    model_names = tuple(model_options[label] for label in selected_models)
    tree_max_depth = 3
    if any(name in ("decision_tree", "random_forest", "gradient_boosting") for name in model_names):
        tree_max_depth = slider_with_number("Tree max depth", 1, 10, 3, "tree_max_depth", container=model_section)
    return ModelSettings(model_names, tree_max_depth)


def comparison_windows(days, horizon_days, minimum_train_days, evaluation_tab):
    minimum_block_days = horizon_days + 1
    default_block_days = horizon_days + 7
    maximum_test_days = max(minimum_block_days, min(90, days - minimum_train_days - minimum_block_days))
    test_days = slider_with_number(
        "Test period (days)",
        min_value=minimum_block_days,
        max_value=maximum_test_days,
        value=min(default_block_days, maximum_test_days),
        key="validation_test_days",
        container=evaluation_tab,
    )
    maximum_final_test_days = max(minimum_block_days, min(90, days - minimum_train_days - test_days))
    final_test_days = slider_with_number(
        "Final test period (days)",
        min_value=minimum_block_days,
        max_value=maximum_final_test_days,
        value=min(max(default_block_days, test_days), maximum_final_test_days),
        key="final_test_days",
        container=evaluation_tab,
    )
    maximum_validation_folds = (days - minimum_train_days - final_test_days) // test_days
    validation_folds = slider_with_number(
        "Validation folds",
        min_value=1,
        max_value=max(1, min(10, maximum_validation_folds)),
        value=min(2, max(1, maximum_validation_folds)),
        key="validation_folds",
        container=evaluation_tab,
    )
    has_enough_history = maximum_validation_folds >= 1
    if not has_enough_history:
        evaluation_tab.warning(
            f"Choose shorter test periods or fetch more data; this setup needs at least {minimum_train_days} training days plus one validation and one final test period."
        )

    validation = ValidationSettings(test_days, validation_folds, final_test_days)
    return validation, has_enough_history


def forecast_controls(market, target_ticker, task, archive_info, ui=st):
    tickers = archive_info["tickers"]
    horizons = {}
    origin = None
    single = task in ("return", "direction", "volatility")
    interval = archive_info["interval"]
    interval_minutes = interval_to_minutes(interval)
    bars_per_day = days_to_bars(1, interval_minutes)
    model_task = "volatility" if task == "volatility_comparison" else task
    setup_tab, horizon_tab, evaluation_tab = ui.tabs(("Model & features", "Horizon & origin", "Walk-forward"))
    evaluation_tab.image(walk_forward_diagram(), width="stretch")
    with setup_tab.expander("Models and input features", expanded=True) as model_section:
        models = model_controls(market, task, MODELS_BY_TASK[model_task], model_section)
        if task == "volatility_comparison":
            ui.caption("Persistence, EWMA, GARCH, and HAR-RV are included automatically. Select the ML models to add.")
            har_windows_days = (1, 7, 30)
        elif task == "volatility" and market == "Crypto":
            har_windows_days = ui.multiselect(
                "HAR-RV windows (calendar days)", range(1, 91), default=(1, 7, 30), key="har_windows", persist_state="page"
            )
            if har_windows_days:
                ui.caption("For a standard next-day HAR-RV forecast, choose 1-hour bars and a 24-bar horizon.")
        else:
            har_windows_days = ()
        har_input_features = tuple(f"har_rv_{days}d" for days in har_windows_days)
        available_features = (
            *ML_FEATURES,
            *archive_info["candle_features"],
            *har_input_features,
            *(f"correlation_{ticker.lower()}" for ticker in tickers if ticker != target_ticker),
        )
        default_features = ("simple_return", "rolling_volatility", *har_input_features)
        if task == "volatility_comparison":
            horizon_minutes = {"1h": 60, "6h": 360, "24h": 1440, "7d": 10080}
            available_horizons = {
                label: duration // interval_minutes
                for label, duration in horizon_minutes.items()
                if duration % interval_minutes == 0
            }
            selected_horizon_labels = ui.multiselect(
                "Forecast horizons",
                tuple(available_horizons),
                default=tuple(available_horizons),
                key="comparison_horizons",
                persist_state="page",
            )
            horizons = {label: available_horizons[label] for label in selected_horizon_labels}
            horizon = max(horizons.values(), default=1)
            horizon_days = max(1, math.ceil(bars_to_days(horizon, interval_minutes)))
        if task == "kou_parameters":
            selected_features = ()
            ui.caption("The models forecast the five pricing parameters. Drift is fitted only during estimation.")
        else:
            selected_features = ui.multiselect(
                "Input features",
                available_features,
                default=default_features,
                key=f"features_{market}_{task}_{target_ticker}",
                persist_state="page",
            )
        if har_input_features:
            ui.caption(
                "Selected HAR-RV windows are available as trailing input features; the HAR-RV benchmark is evaluated separately."
            )
        volatility_window = 1
        if any(needs_feature_window(name) for name in selected_features):
            volatility_window = slider_with_number(
                "Rolling feature lookback (bars)",
                min_value=2,
                max_value=500,
                value=30,
                key="volatility_window",
                container=model_section,
            )
    with horizon_tab:
        days = archive_info["days"]
        ui.caption(
            f"Using saved archive: {archive_info['start'][:10]} to {archive_info['end'][:10]} · {len(tickers)} ticker(s) · change it on the Archive page."
        )
        kou_window_days = 30
        kou_sample_bars = 1
        if task == "kou_parameters":
            maximum_kou_window_days = max(7, min(90, days - 2))
            kou_window_days = slider_with_number(
                "Kou input history (days)",
                min_value=7,
                max_value=maximum_kou_window_days,
                value=min(30, maximum_kou_window_days),
                key="kou_estimation_window_days",
                container=horizon_tab,
            )
            horizon_days = slider_with_number(
                "Parameter forecast horizon (days)",
                min_value=1,
                max_value=max(1, min(30, days // 3)),
                value=1,
                key="kou_horizon_days",
                container=horizon_tab,
            )
            horizon = horizon_days * bars_per_day
            kou_sample_bars = kou_controls(interval_minutes, kou_window_days, horizon_days, ui=horizon_tab)
        elif single:
            origin, horizon = forecast_origin(target_ticker, archive_info, interval_minutes, ui=horizon_tab)
        else:
            ui.caption("Comparison horizons cover up to seven days.")
    with evaluation_tab:
        if single:
            validation, has_enough_history = evaluation_controls(
                origin,
                archive_info,
                horizon,
                interval_minutes,
                volatility_window,
                har_windows_days,
                task,
                ui=evaluation_tab,
            )
        else:
            minimum_train = kou_window_days + horizon_days + 7 if task == "kou_parameters" else 14 + max(har_windows_days)
            validation, has_enough_history = comparison_windows(days, horizon_days, minimum_train, evaluation_tab)

    forecast = ForecastSettings(
        target_ticker,
        model_task,
        horizon,
        volatility_window,
        tuple(selected_features),
        tuple(har_windows_days),
        kou_window_days=kou_window_days,
        kou_sample_bars=kou_sample_bars,
    )
    ready = has_enough_history
    if not models.names:
        ui.info("Select at least one model.")
        ready = False
    elif not selected_features and task != "kou_parameters":
        ui.info("Select at least one input feature.")
        ready = False
    elif task == "volatility_comparison" and not horizons:
        ui.info("Select at least one forecast horizon.")
        ready = False
    return forecast, validation, models, horizons, ready, origin
