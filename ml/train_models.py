"""Prepare the time split and start the selected prediction task."""

import pandas as pd

from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from ml.prepare_data import prepare_dataset
from ml.results import ForecastResult, WalkForwardResult
from ml.settings import ForecastSettings, ModelSettings, ValidationSettings
from ml.tasks.direction import train_direction
from ml.tasks.kou import KOU_FEATURES, KOU_TARGETS, predict_kou_parameters, train_kou_parameters
from ml.tasks.returns import train_return
from ml.tasks.volatility import train_volatility
from ml.evaluation.walk_forward import evaluate_walk_forward


def train_models(market: MarketData, forecast: ForecastSettings, validation=ValidationSettings(), models=ModelSettings(), progress_callback=None, shared_features=None):
    if progress_callback:
        progress_callback(0.0, "Preparing the ML dataset")
    target_ticker = forecast.ticker
    task = forecast.task
    horizon = forecast.horizon
    interval = market.interval
    interval_minutes = interval_to_minutes(interval)
    features = list(KOU_FEATURES if task == "kou_parameters" else forecast.features)
    har_windows_days = forecast.har_windows_days if task == "volatility" else ()
    har_features = [f"har_rv_{days}d" for days in har_windows_days]
    model_names = models.names
    tree_max_depth = models.tree_max_depth
    kou_estimation_window = forecast.kou_window_days * market.bars_per_day if task == "kou_parameters" else None
    kou_estimate_step = forecast.kou_step_days * market.bars_per_day if task == "kou_parameters" else None
    target = {"direction": "future_direction", "return": "future_return", "volatility": "future_volatility", "kou_parameters": list(KOU_TARGETS)}[task]
    dataset = prepare_dataset(market, forecast, include_latest_kou=task == "kou_parameters", shared_features=shared_features)
    if task == "kou_parameters":
        latest = dataset.tail(1)[["timestamp", "spot_price", *features]]
        print(f"Kou boundary hits over {dataset.attrs['window_count']} windows: {dataset.attrs['boundary_counts']}")
        dataset = dataset.iloc[:-1]
    print(f"Target ticker: {target_ticker}")
    print(f"Target feature: {', '.join(target) if isinstance(target, list) else target}")
    print(f"Training features: {', '.join(features)}")
    if har_features:
        print(f"HAR-RV windows: {', '.join(har_features)}")
    print(f"Interval: {interval}; prediction horizon: {horizon} bar(s)")
    print(f"Feature window: {forecast.window} returns")
    if task == "kou_parameters":
        print(f"Kou estimation window: {kou_estimation_window} bars; new estimates every {kou_estimate_step} bars")
    if progress_callback:
        progress_callback(0.1, "Prepared dataset; starting model evaluation")
    def train_task(train, test, selected_features, selected_target, include_predictions=False):
        if task == "kou_parameters":
            return train_kou_parameters(train, test, selected_features, model_names, tree_max_depth, include_predictions=include_predictions)
        if task == "volatility":
            context = dataset[(dataset["timestamp"] > train["timestamp"].max()) & (dataset["timestamp"] <= test["timestamp"].max())]
            return train_volatility(train, test, selected_features, selected_target, model_names, tree_max_depth, har_features, horizon, context, include_predictions=include_predictions)
        if task == "return":
            return train_return(train, test, selected_features, selected_target, model_names, tree_max_depth, har_features, include_predictions)
        return train_direction(train, test, selected_features, selected_target, model_names, tree_max_depth, har_features)

    def report_evaluation_progress(fraction, message):
        if progress_callback:
            progress_callback(0.1 + 0.9 * fraction, message)

    folds, average, final_test = evaluate_walk_forward(dataset, train_task, features, target, horizon, interval, validation, progress_callback=report_evaluation_progress)
    results = WalkForwardResult(forecast, models, interval, features, folds, average, final_test)
    if task in ("return", "volatility", "kou_parameters"):
        duration = pd.Timedelta(minutes=horizon * interval_minutes)
        timestamp = final_test.timestamps[-1]
        actual = final_test.actual_values[-1]
        predictions = {name: values[-1] for name, values in final_test.predictions.items()}
        if task == "kou_parameters":
            actual = dict(zip(KOU_TARGETS, actual))
            predictions = {name: dict(zip(KOU_TARGETS, values)) for name, values in predictions.items()}
        final_test.last_forecast = ForecastResult(timestamp, timestamp + duration, final_test.spot_prices[-1], predictions, actual)

    if task == "kou_parameters":
        # After scoring the holdout, refit on every completed horizon for the latest price.
        fitted = predict_kou_parameters(dataset, latest, features, model_names, tree_max_depth)
        predictions = {name: values.iloc[0].to_dict() for name, values in fitted.items()}
        predictions["persistence"] = dict(zip(KOU_TARGETS, latest[list(KOU_FEATURES)].iloc[0]))
        timestamp = latest["timestamp"].iloc[0]
        results.latest_forecast = ForecastResult(timestamp, timestamp + duration, latest["spot_price"].iloc[0], predictions)
        results.kou_boundary_counts = dataset.attrs["boundary_counts"]
        results.kou_window_count = dataset.attrs["window_count"]
    return results
