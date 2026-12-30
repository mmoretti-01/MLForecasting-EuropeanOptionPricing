"""Read historical option chains without accessing the network."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


REPLAY_MINUTES = 10
OPTIONS_DIR = Path(__file__).resolve().parent / "local" / "options"


@dataclass
class OptionChain:
    timestamp: pd.Timestamp
    expiry: pd.Timestamp
    quotes: pd.DataFrame

    @property
    def time_to_expiry(self):
        return self.expiry - self.timestamp

    @property
    def strikes(self):
        return self.quotes.strike_price.unique()

    @property
    def forward(self):
        """Median positive underlying reference for this expiry."""
        prices = self.quotes.underlying_price
        valid = prices[np.isfinite(prices) & (prices > 0)]
        return float(valid.median()) if len(valid) else None

    def forward_and_atm_iv(self):
        """Interpolate mark IV only when the forward is bracketed."""
        forward = self.forward
        if forward is None:
            return None
        iv = self.quotes.mark_iv
        valid = self.quotes[np.isfinite(iv) & (iv > 0)]
        smile = valid.groupby("strike_price").mark_iv.mean()
        if smile.empty or not smile.index.min() <= forward <= smile.index.max():
            return None
        return float(forward), float(np.interp(forward, smile.index, smile) / 100)

    @property
    def calls(self):
        return self.quotes[self.quotes.type == "call"].set_index("strike_price")

    @property
    def puts(self):
        return self.quotes[self.quotes.type == "put"].set_index("strike_price")


class OptionData:
    def __init__(self, coin, max_age_minutes=5):
        if not 0 < max_age_minutes <= REPLAY_MINUTES:
            raise ValueError(f"Quote age must be positive and at most {REPLAY_MINUTES} minutes.")
        self.coin = coin.upper()
        self.folder = OPTIONS_DIR / self.coin
        self.max_age = pd.Timedelta(minutes=max_age_minutes)

    @property
    def delivery_file(self):
        return self.folder / "delivery_prices.json"

    def delivery_prices(self):
        return json.loads(self.delivery_file.read_text()) if self.delivery_file.exists() else {}

    def delivery_price(self, expiry):
        if expiry == expiry.normalize() + pd.Timedelta(hours=8):
            return self.delivery_prices().get(str(expiry.date()))

    def path(self, day):
        return self.folder / f"{day:%Y-%m-%d}.parquet"

    @property
    def timestamps(self):
        days = sorted(path.stem for path in self.folder.glob("*.parquet"))
        return pd.to_datetime(days, utc=True) + pd.Timedelta(hours=8)

    def snapshot(self, timestamp):
        timestamp = pd.to_datetime(timestamp, utc=True)
        if timestamp != timestamp.normalize() + pd.Timedelta(hours=8):
            raise ValueError("The archive contains only 08:00 UTC snapshots.")
        quotes = pd.read_parquet(self.path(timestamp))
        age = timestamp - quotes.timestamp
        known = (quotes.snapshot_utc == timestamp) & (quotes.local_timestamp <= timestamp)
        valid = known & age.between(pd.Timedelta(0), self.max_age) & (quotes.expiration > timestamp)
        quotes = quotes.loc[valid].copy()
        quotes["age_seconds"] = age[valid].dt.total_seconds()
        quotes["spread"] = quotes.ask_price - quotes.bid_price
        quotes["midpoint"] = (quotes.ask_price + quotes.bid_price) / 2
        return quotes

    def option_chain(self, timestamp, expiry):
        timestamp = pd.to_datetime(timestamp, utc=True)
        expiry = pd.to_datetime(expiry, utc=True)
        quotes = self.snapshot(timestamp)
        chain = quotes[quotes.expiration == expiry]
        if chain.empty:
            raise ValueError("No quotes meet the age limit for this exact expiry.")
        return OptionChain(timestamp, expiry, chain)

    def available_horizons(self):
        horizons = []
        for timestamp in self.timestamps:
            expiries = self.snapshot(timestamp).expiration.unique()
            horizons.extend(expiries - timestamp)
        return pd.Series(horizons, dtype="timedelta64[ns]").value_counts().sort_index()
