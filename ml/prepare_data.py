"""Load saved prices and coordinate ML dataset preparation."""

import numpy as np
import pandas as pd

from analysis.candle_features import add_candle_features
from data.market_data import MarketData
from data.time_utils import interval_to_minutes
from ml.datasets.features import build_past_features, ewma_variance, past_realized_volatility
from ml.datasets.kou import prepare_kou_dataset
from ml.datasets.targets import add_future_target
from ml.settings import ForecastSettings


def load_prices(market, target_ticker, related_tickers, rows=slice(None)):
    candles = market.candles(target_ticker).iloc[rows]
    valid = np.isfinite(candles["Close"].to_numpy())
    prices = {target_ticker: candles["Close"].to_numpy()[valid]}
    prices.update({ticker: market.close(ticker).to_numpy()[rows][valid] for ticker in related_tickers})
    return prices, candles.index[valid], candles.loc[valid].reset_index(drop=True)


def feature_history(ticker, features, window, interval, data_file, dates):
    market = MarketData(data_file)
    candles = market.candles(ticker)
    valid = np.flatnonzero(np.isfinite(candles["Close"].to_numpy()))
    first = 0
    if dates:
        # Slice the valid row numbers before copying the candle columns. String
        # bounds keep the CLI's date-only end inclusive through the entire day.
        bounds = candles.index.slice_indexer(str(dates[0]), str(dates[1]))
        left, right = valid.searchsorted([bounds.start, bounds.stop])
        if right - left < 2:
            raise ValueError("Choose a period with at least two saved candles.")
        first = min(window, left)
        valid = valid[left - first:right]
    if len(valid) < 2:
        raise ValueError("The archive needs at least two usable candles.")
    candles = candles.iloc[valid]
    timestamps = candles.index
    prices = {ticker: candles["Close"].to_numpy()}
    candles = candles.reset_index(drop=True)
    # A shorter history yields no complete rolling values. Unwindowed features
    # such as volume and simple returns can still be displayed.
    window = min(window, len(candles))
    required = set(features)
    frame = build_past_features(prices, timestamps, ticker, (), window, 1, interval_to_minutes(interval), (), required)
    add_candle_features(frame, candles, required, window)
    if "volume" in required:
        frame["volume"] = candles["Volume"].to_numpy()

    frame = frame.set_index("timestamp").iloc[first:][list(features)]
    if frame.empty or (frame.count() < 2).any():
        raise ValueError("Each feature needs at least two values. Extend the date range or shorten the lookback.")
    return frame


def prepare_features(market, forecast, rows=slice(None)):
    """Build the historical inputs shared across forecast horizons."""
    ticker = forecast.ticker
    required = set(forecast.features)
    related = tuple(name for name in market.tickers if name != ticker and f"correlation_{name.lower()}" in required)
    prices, timestamps, candles = load_prices(market, ticker, related, rows)
    interval_minutes = interval_to_minutes(market.interval)
    har_windows = forecast.har_windows_days if forecast.task == "volatility" else ()
    if forecast.task == "volatility":
        required.discard("past_realized_volatility")
        required.add("ewma_variance")
        required.update(f"har_rv_{days}d" for days in har_windows)

    frame = build_past_features(prices, timestamps, ticker, related, forecast.window, forecast.horizon, interval_minutes, har_windows, required, market.bars_per_day)
    if rows.start and "ewma_variance" in required:
        # EWMA has infinite memory. Only this cheap filter needs earlier closes.
        history = market.close(ticker).iloc[:rows.stop].dropna().to_numpy()
        returns = np.r_[0., np.log1p(history[1:] / history[:-1] - 1)]
        frame["ewma_variance"] = ewma_variance(returns, market.bars_per_day)[-len(frame):]
    add_candle_features(frame, candles, required, forecast.window)
    return frame


def prepare_dataset(market: MarketData, forecast: ForecastSettings, include_latest_kou=False, shared_features=None, keep_unlabelled=False):
    ticker = forecast.ticker
    task = forecast.task
    horizon = forecast.horizon
    interval_minutes = interval_to_minutes(market.interval)
    bar_duration = pd.Timedelta(minutes=interval_minutes)

    if task == "kou_parameters":
        prices, timestamps, _ = load_prices(market, ticker, ())
        window = forecast.kou_window_days * market.bars_per_day
        step = forecast.kou_step_days * market.bars_per_day
        return prepare_kou_dataset(prices, timestamps, ticker, interval_minutes, bar_duration, horizon, window, step, include_latest_kou, forecast.kou_sample_bars)

    frame = prepare_features(market, forecast) if shared_features is None else shared_features.copy(deep=False)
    if not 0 < horizon < len(frame):
        raise ValueError("Choose a positive horizon shorter than the price history.")
    timestamps = pd.DatetimeIndex(frame["timestamp"])
    required = set(forecast.features)
    if task == "volatility":
        log_returns = np.log1p(frame["simple_return"].to_numpy()[1:])
        frame["past_realized_volatility"] = past_realized_volatility(log_returns, horizon)
        required.update(["simple_return", "past_realized_volatility", "ewma_variance"])
        required.update(f"har_rv_{days}d" for days in forecast.har_windows_days)

    frame = add_future_target(frame, frame["spot_price"].to_numpy(), timestamps, horizon, bar_duration, task, market.stocks)
    if not keep_unlabelled:
        required.add(f"future_{task}")
    unknown = required.difference(frame.columns)
    if unknown:
        raise ValueError(f"Unavailable features: {sorted(unknown)}")
    return frame.dropna(subset=sorted(required)).reset_index(drop=True)
