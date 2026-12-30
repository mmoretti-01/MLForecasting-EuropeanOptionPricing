"""Shared settings for the ML scripts and app."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ForecastSettings:
    ticker: str
    task: str
    horizon: int  # Bars ahead
    window: int = 30  # Bars of feature history
    features: tuple[str, ...] = ("simple_return", "rolling_volatility")
    har_windows_days: tuple[int, ...] = (1, 7, 30)
    kou_window_days: int = 30
    kou_step_days: int = 1
    kou_sample_bars: int = 1


@dataclass(frozen=True)
class ValidationSettings:
    test_days: int = 1
    validation_folds: int = 1
    final_test_days: int = 1
    training_days: int | None = None
    mode: str = "expanding"

    def check_windows(self, minimum):
        windows = (self.training_days, self.test_days, self.final_test_days)
        if any(days is not None and days < minimum for days in windows):
            raise ValueError(f"This horizon needs at least {minimum} days per window. Choose a shorter horizon or another configuration.")

    @property
    def evaluation_days(self):
        return self.validation_folds * self.test_days + self.final_test_days


@dataclass(frozen=True)
class ModelSettings:
    names: tuple[str, ...] = ("decision_tree",)
    tree_max_depth: int = 3

def warmup_bars(task, lookback, horizon, har_days, bars_per_day):
    if task == "volatility":
        return max(lookback, horizon, max(har_days, default=0) * bars_per_day)
    return lookback
