"""Results from a forecast, a validation fold and a complete model run."""

from dataclasses import dataclass

import pandas as pd

from ml.settings import ForecastSettings, ModelSettings


@dataclass
class ForecastResult:
    timestamp: pd.Timestamp
    target_end: pd.Timestamp
    spot_price: float
    predictions: dict[str, float | dict[str, float]]
    actual: float | dict[str, float] | None = None


@dataclass
class ValidationResult:
    fold: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    training_rows: int
    test_rows: int
    scores: dict[str, float]


@dataclass
class FinalTestResult:
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    requested_days: int
    training_rows: int
    test_rows: int
    scores: dict[str, float]
    predictions: dict[str, list]
    actual_values: list
    spot_prices: list[float]
    timestamps: list[pd.Timestamp]
    horizon_days: float
    last_forecast: ForecastResult | None = None


@dataclass
class WalkForwardResult:
    settings: ForecastSettings
    models: ModelSettings
    interval: str
    features: list[str]
    validation_folds: list[ValidationResult]
    validation_average: dict[str, float]
    final_test: FinalTestResult
    latest_forecast: ForecastResult | None = None
    kou_boundary_counts: dict[str, int] | None = None
    kou_window_count: int | None = None
