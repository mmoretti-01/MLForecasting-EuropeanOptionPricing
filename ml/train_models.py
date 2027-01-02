"""Coordinate the ML tasks shared by the app and command-line scripts."""

import numpy as np
import pandas as pd

from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from ml.evaluation.walk_forward import evaluate_walk_forward
from ml.forecaster import Forecaster
from ml.prepare_data import prepare_dataset, prepare_features
from data.stock_time import sessions_before
from ml.results import ForecastResult, WalkForwardResult
from ml.settings import ForecastSettings, ModelSettings, ValidationSettings, warmup_bars
from ml.tasks.kou import KOU_FEATURES, KOU_TARGETS, predict_kou_parameters, train_kou_parameters


def forecast_settings(config, market, observation, expiry):
    if config.interval != market.interval or config.ticker not in market.tickers:
        raise ValueError(f"Open an archive containing {config.ticker} at {config.interval}.")
    bar = pd.Timedelta(minutes=interval_to_minutes(config.interval))
    duration = expiry - observation
    horizon, remainder = divmod(duration, bar)
    if horizon <= 0 or remainder:
        raise ValueError("The forecast period must span a whole number of candles.")
    config.validation.check_windows(duration.days + 1)
    return config.settings(int(horizon))


def predict_selected(config, market, observation, expiry):
    """Refit one fixed model at entry with the same history and label cutoff as evaluation."""
    settings = forecast_settings(config, market, observation, expiry)
    rows = history_rows(market, settings, config.validation, observation)
    features = prepare_features(market, settings, rows)
    forecaster = Forecaster(market, settings, config.models, features)
    result = forecaster.predict(observation, config.validation, config.selected_model)
    if config.selected_model not in result.predictions:
        raise ValueError(f"No valid forecast from {config.selected_model}.")
    return result.predictions[config.selected_model]


def run_forecast(config, market, observation, expiry, progress_callback=None, include_actual=True):
    """Evaluate the saved configuration and refit at the selected observation."""
    settings = forecast_settings(config, market, observation, expiry)
    return train_models(market, settings, config.validation, config.models, progress_callback,
                        origin=observation, include_actual=include_actual)


def history_rows(market, forecast, validation, origin):
    """Keep the first training window, feature warm-up and evaluation folds."""
    times = market.timestamps
    stop = times.searchsorted(origin, side="right")
    if not stop or times[stop - 1] != origin:
        raise ValueError(f"No candle closes at {origin}.")
    if validation.training_days is None:
        return slice(0, stop)
    days = validation.training_days + validation.evaluation_days
    first = sessions_before(origin, days) if market.stocks else origin - pd.Timedelta(days=days)
    warmup = warmup_bars(forecast.task, forecast.window, forecast.horizon, forecast.har_windows_days, market.bars_per_day)
    start = times.searchsorted(first) - warmup
    if first < times[0] or (start < 0 and not market.stocks):
        raise ValueError("Your archive starts too late for the selected training window and feature lookback. Add earlier candles in Archive, or shorten the training window or feature lookback.")
    return slice(max(0, start), stop)


def realised_outcome(market, forecast, result):
    """Read the held-out price path only after refitting and prediction."""
    prices = market.close(forecast.ticker).loc[result.timestamp:result.target_end].to_numpy()
    if len(prices) != forecast.horizon + 1 or not np.isfinite(prices).all():
        return None
    if forecast.task == "volatility":
        return float(np.linalg.norm(np.diff(np.log(prices))))
    if forecast.task == "direction":
        return float(prices[-1] > prices[0])
    return float(prices[-1] / prices[0] - 1)


def train_models(market: MarketData, forecast: ForecastSettings, validation=ValidationSettings(), models=ModelSettings(),
                 progress_callback=None, shared_features=None, origin=None, include_actual=True):
    if progress_callback:
        progress_callback(0.0, "Preparing the ML dataset")
    if forecast.task == "kou_parameters":
        return train_kou(market, forecast, validation, models, progress_callback)

    if origin is not None and shared_features is None:
        origin = pd.to_datetime(origin, utc=True)
        rows = history_rows(market, forecast, validation, origin)
        shared_features = prepare_features(market, forecast, rows)
    forecaster = Forecaster(market, forecast, models, shared_features)
    result = forecaster.run(origin, validation, progress_callback)
    if include_actual and origin is not None:
        result.latest_forecast.actual = realised_outcome(market, forecast, result.latest_forecast)
    return result


def train_kou(market, forecast, validation, models, progress_callback):
    features = list(KOU_FEATURES)
    dataset = prepare_dataset(market, forecast, include_latest_kou=True)
    latest = dataset.tail(1)[["timestamp", "spot_price", *features]]
    dataset = dataset.iloc[:-1]

    def train_task(train, test, selected_features, selected_target, include_predictions=False):
        return train_kou_parameters(train, test, selected_features, models.names, models.tree_max_depth, include_predictions)

    folds, average, test = evaluate_walk_forward(dataset, train_task, features, list(KOU_TARGETS), forecast.horizon,
                                                market.interval, validation, progress_callback)
    results = WalkForwardResult(forecast, models, market.interval, features, folds, average, test)
    duration = pd.Timedelta(minutes=forecast.horizon * interval_to_minutes(market.interval))
    timestamp = test.timestamps[-1]
    actual = dict(zip(KOU_TARGETS, test.actual_values[-1]))
    predictions = {name: dict(zip(KOU_TARGETS, values[-1])) for name, values in test.predictions.items()}
    test.last_forecast = ForecastResult(timestamp, timestamp + duration, test.spot_prices[-1], predictions, actual)

    fitted = predict_kou_parameters(dataset, latest, features, models.names, models.tree_max_depth)
    predictions = {name: values.iloc[0].to_dict() for name, values in fitted.items()}
    predictions["persistence"] = dict(zip(KOU_TARGETS, latest[features].iloc[0]))
    timestamp = latest["timestamp"].iloc[0]
    results.latest_forecast = ForecastResult(timestamp, timestamp + duration, latest["spot_price"].iloc[0], predictions)
    results.kou_boundary_counts = dataset.attrs["boundary_counts"]
    results.kou_window_count = dataset.attrs["window_count"]
    return results
