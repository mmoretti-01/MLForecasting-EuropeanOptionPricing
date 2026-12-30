"""Extend saved candles at either end and retain the requested history."""

from datetime import timedelta
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data.market_data import MarketData
from data.stock_time import schedule
from data.time_utils import interval_to_minutes


def save_candles(output, data, tickers, information, timestamps, interval, stocks=False):
    """Stage and check the complete array before replacing the live archive."""
    output = Path(output)
    if not tickers or not len(timestamps):
        raise ValueError("No candles returned. Existing archive preserved.")
    for ticker, values in zip(tickers, data):
        close = values[information.index("Close")]
        if not np.any(np.isfinite(close) & (close > 0)):
            raise ValueError(f"No valid closes for {ticker}. Existing archive preserved.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / "candles.npz"
        np.savez_compressed(path, data=data, tickers=tickers, information=information, timestamps=timestamps,
                            interval=interval, stocks=stocks)
        path.replace(output)


def update_history(archive, days, end, export, progress_callback, close_times=False):
    cutoff = end - timedelta(days=days)
    bar = timedelta(minutes=interval_to_minutes(archive.interval))
    oldest = archive.timestamps[0].to_pydatetime()
    latest = archive.timestamps[-1].to_pydatetime()

    # Each export fetches whole days backwards from its own end time.
    ranges = []
    first = cutoff + bar if close_times else cutoff
    extend = first < oldest < end
    refresh = latest < end
    if archive.stocks:
        # Closed markets can leave a legitimate gap at either end.
        sessions = schedule()
        first_close = (sessions.open + bar).clip(upper=sessions.close)
        extend = extend and ((sessions.close >= first) & (first_close < oldest)).any()
        refresh = refresh and ((sessions.close > latest) & (first_close <= end)).any()
    if extend:
        ranges.append((ceil((oldest - cutoff) / timedelta(days=1)), oldest))
    if refresh:
        recent = ceil((end - latest) / timedelta(days=1))
        ranges.append((min(days, max(1, recent)), end))
    if not ranges and first <= oldest and latest <= end:
        return archive.data

    with TemporaryDirectory(dir=archive.path.parent) as folder:
        sources = [archive]
        for i, (count, until) in enumerate(ranges):
            def report(fraction, message):
                if progress_callback:
                    progress_callback((i + fraction) / len(ranges), message)

            path = Path(folder) / f"part_{i}.npz"
            export(tickers=archive.tickers, days=count, interval=archive.interval, output=path, progress_callback=report, end=until)
            part = MarketData(path)
            if len(part.timestamp_strings):
                sources.append(part)

        timestamps = np.unique(np.concatenate([source.timestamp_strings for source in sources]))
        timestamps = timestamps[(timestamps >= first.isoformat()) & (timestamps <= end.isoformat())]
        if not len(timestamps):
            raise ValueError("No candles returned for the requested period. Existing archive preserved.")
        data = np.full((len(archive.tickers), len(archive.information), len(timestamps)), np.nan)
        for source in sources:
            times = source.timestamp_strings
            keep = (times >= first.isoformat()) & (times <= end.isoformat())
            positions = timestamps.searchsorted(times[keep])
            values = source.data[:, :, keep]
            data[:, :, positions] = np.where(np.isfinite(values), values, data[:, :, positions])

        save_candles(archive.path, data, archive.tickers, archive.information, timestamps, archive.interval, archive.stocks)
    return data
