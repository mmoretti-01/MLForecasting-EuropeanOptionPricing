"""Fit at one origin or evaluate earlier folds ending at that same origin."""

import numpy as np
import pandas as pd

from data.time_utils import interval_to_minutes
from data.stock_time import forecast_end
from ml.evaluation.walk_forward import evaluate_walk_forward, training_data
from ml.models import fit_models
from ml.prepare_data import prepare_dataset
from ml.results import ForecastResult, WalkForwardResult
from ml.settings import ModelSettings, ValidationSettings
from ml.tasks.direction import train_direction
from ml.tasks.returns import train_return
from ml.tasks.volatility import predict_variances, train_volatility


class Forecaster:
    def __init__(self, market, settings, models=ModelSettings(), shared_features=None):
        if settings.task not in ("direction", "return", "volatility"):
            raise ValueError("Choose direction, return or volatility.")
        self.settings = settings
        self.models = models
        self.interval = market.interval
        self.stocks = market.stocks
        self.duration = pd.Timedelta(minutes=settings.horizon * interval_to_minutes(self.interval))
        self.features = list(settings.features)
        self.target = f"future_{settings.task}"
        self.frame = prepare_dataset(market, settings, shared_features=shared_features, keep_unlabelled=True)
        self.labelled = self.frame.dropna(subset=[self.target])
        if self.labelled.empty:
            raise ValueError("No completed training targets. Check the horizon, lookback and available history.")
        self.latest = market.close(settings.ticker).last_valid_index()

    def _target_end(self, origin):
        if self.stocks:
            return forecast_end(origin, self.settings.horizon, interval_to_minutes(self.interval))
        return origin + self.duration

    def _origin(self, date):
        origin = self.latest if date is None else pd.to_datetime(date, utc=True)
        if not self.frame.timestamp.eq(origin).any():
            raise ValueError(f"No usable candle at {origin}. Check the exact close time and feature history.")
        return origin

    def _volatility_inputs(self, train, test):
        har = [f"har_rv_{days}d" for days in self.settings.har_windows_days]
        times = self.frame.timestamp
        window = (times > train.timestamp.iloc[-1]) & (times <= test.timestamp.iloc[-1])
        context = self.frame.loc[window, ["timestamp", "simple_return"]]
        return har, self.settings.horizon, context

    def _score(self, train, test, features, target, include_predictions=False):
        args = (train, test, features, target, self.models.names, self.models.tree_max_depth)
        if self.settings.task == "volatility":
            return train_volatility(*args, *self._volatility_inputs(train, test), include_predictions=include_predictions)
        if self.settings.task == "return":
            return train_return(*args, include_predictions=include_predictions)
        return train_direction(*args)

    def evaluate(self, date=None, validation=ValidationSettings(), progress_callback=None):
        origin = self._origin(date)
        folds, average, test = evaluate_walk_forward(self.labelled, self._score, self.features, self.target,
                                                    self.settings.horizon, self.interval, validation, progress_callback, origin)
        if self.stocks:
            test.horizon_days = (self._target_end(origin) - origin) / pd.Timedelta(days=1)
        if test.predictions:
            predictions = {name: values[-1] for name, values in test.predictions.items()}
            timestamp = test.timestamps[-1]
            test.last_forecast = ForecastResult(timestamp, self._target_end(timestamp), test.spot_prices[-1], predictions, test.actual_values[-1])
        return WalkForwardResult(self.settings, self.models, self.interval, self.features, folds, average, test)

    def predict(self, date=None, validation=ValidationSettings(), selected=None):
        origin = self._origin(date)
        train = training_data(self.labelled, origin, self.duration, validation, origin)
        row = self.frame[self.frame.timestamp == origin]
        inputs = row.drop(columns=self.target)
        names = tuple(name for name in self.models.names if selected is None or name == selected)
        args = (train, inputs, self.features, self.target, names)
        if self.settings.task == "volatility":
            variances = predict_variances(*args, self.models.tree_max_depth, *self._volatility_inputs(train, inputs), selected=selected)
            predictions = {name.lower().replace(" ", "_"): float(np.sqrt(v[0])) for name, v in variances.items()}
        else:
            fitted = fit_models(*args, self.settings.task, self.models.tree_max_depth)
            predictions = {name: float(values[0]) for name, values in fitted.items()}

        actual = row[self.target].iloc[0]
        return ForecastResult(origin, self._target_end(origin), float(row.spot_price.iloc[0]), predictions,
                              None if pd.isna(actual) else float(actual))

    def run(self, date=None, validation=ValidationSettings(), progress_callback=None):
        def progress(fraction, message):
            if progress_callback:
                progress_callback(0.85 * fraction, message)

        result = self.evaluate(date, validation, progress)
        if progress_callback:
            progress_callback(0.9, "Refitting on completed outcomes at the forecast origin")
        result.latest_forecast = self.predict(date, validation)
        if progress_callback:
            progress_callback(1.0, "Forecast complete")
        return result
