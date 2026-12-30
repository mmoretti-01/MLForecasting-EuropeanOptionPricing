"""Read one saved market archive and access its candles by ticker."""

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from data.time_utils import days_to_bars, interval_to_minutes


class MarketData:
    def __init__(self, data_file):
        self.path = Path(data_file)
        with np.load(self.path, allow_pickle=False) as saved:
            self.tickers = saved["tickers"].astype(str).tolist()
            self.information = saved["information"].astype(str).tolist()
            self.interval = str(saved["interval"].item()) if "interval" in saved else ""
            self.legacy_stock = "stocks" not in saved and self.path.name == "stock_data.npz"
            self.stocks = bool(saved["stocks"]) if "stocks" in saved else self.legacy_stock
            if self.legacy_stock and not self.interval:
                self.interval = self.infer_interval(pd.to_datetime(saved["timestamps"], utc=True))

    @cached_property
    def timestamp_strings(self):
        with np.load(self.path, allow_pickle=False) as saved:
            values = saved["timestamps"]
        if self.legacy_stock and self.interval:
            from data.stock_time import close_times
            times = close_times(pd.to_datetime(values, utc=True), interval_to_minutes(self.interval))
            return np.array([t.isoformat() for t in times])
        return values

    @cached_property
    def timestamps(self):
        return pd.to_datetime(self.timestamp_strings, utc=True)

    @cached_property
    def data(self):
        # The archive page can read metadata without decompressing every candle.
        with np.load(self.path, allow_pickle=False) as saved:
            return saved["data"]

    @property
    def bars_per_day(self):
        if self.stocks:
            from data.stock_time import bars_per_session
            return bars_per_session(interval_to_minutes(self.interval))
        return days_to_bars(1, interval_to_minutes(self.interval))

    def infer_interval(self, timestamps=None):
        """Estimate the bar spacing for plots of older archives."""
        times = self.timestamps if timestamps is None else timestamps
        if len(times) < 2:
            return ""
        minutes = int(times.to_series().diff().mode().iloc[0].total_seconds() / 60)
        if minutes > 0 and 1440 % minutes == 0:
            return "1d" if minutes == 1440 else f"{minutes}m"
        return ""

    def candles(self, ticker):
        values = self.data[self.tickers.index(ticker)].T
        return pd.DataFrame(values, index=self.timestamps, columns=self.information)

    def close(self, ticker):
        return self.candles(ticker)["Close"]

    def close_at(self, ticker, timestamp):
        """Use the last completed candle only while it is less than one interval old."""
        if ticker not in self.tickers or not self.interval:
            return None
        timestamp = pd.to_datetime(timestamp, utc=True)
        i = self.timestamps.searchsorted(timestamp, side="right") - 1
        if i < 0 or timestamp - self.timestamps[i] >= pd.Timedelta(minutes=interval_to_minutes(self.interval)):
            return None
        price = self.close(ticker).iloc[i]
        if np.isfinite(price) and price > 0:
            return self.timestamps[i], float(price)

    def volume(self, ticker):
        return self.candles(ticker)["Volume"]

    def returns(self, ticker):
        """Simple returns indexed by the later timestamp of each price pair."""
        # Only the analysis package needs the compiled C++ library.
        from analysis.returns import simple_returns

        return pd.Series(simple_returns(self.close(ticker)), index=self.timestamps[1:], name="simple_return")
