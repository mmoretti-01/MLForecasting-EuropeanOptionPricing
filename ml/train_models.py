"""Coordinate the ML tasks shared by the app and command-line scripts."""

import pandas as pd

from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from ml.evaluation.walk_forward import evaluate_walk_forward
from ml.forecaster import Forecaster
from ml.prepare_data import prepare_dataset
from ml.results import ForecastResult, WalkForwardResult
from ml.settings import ForecastSettings, ModelSettings, ValidationSettings
from ml.tasks.kou import KOU_FEATURES, KOU_TARGETS, predict_kou_parameters, train_kou_parameters


def train_models(market: MarketData, forecast: ForecastSettings, validation=ValidationSettings(), models=ModelSettings(),
                 progress_callback=None, shared_features=None, origin=None):
    if progress_callback:
        progress_callback(0.0, "Preparing the ML dataset")
    if forecast.task == "kou_parameters":
        return train_kou(market, forecast, validation, models, progress_callback)

    forecaster = Forecaster(market, forecast, models, shared_features)
    return forecaster.run(origin, validation, progress_callback)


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
