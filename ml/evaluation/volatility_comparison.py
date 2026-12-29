"""Run the same volatility models over several forecast horizons."""

from dataclasses import replace

from ml.prepare_data import prepare_features
from ml.forecaster import Forecaster


def compare_volatility_horizons(horizons, market, forecast, validation, models, progress_callback=None):
    shared_features = prepare_features(market, forecast)
    results = {}
    for position, (label, horizon) in enumerate(horizons.items()):
        def report_progress(fraction, message):
            if progress_callback:
                progress_callback((position + fraction) / len(horizons), f"{label}: {message}")

        current = replace(forecast, horizon=horizon)
        forecaster = Forecaster(market, current, models, shared_features)
        results[label] = forecaster.evaluate(validation=validation, progress_callback=report_progress)
    return results
