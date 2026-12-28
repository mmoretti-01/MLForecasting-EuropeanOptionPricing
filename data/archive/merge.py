"""Extend saved candles at either end and retain the requested history."""

from datetime import timedelta
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data.market_data import MarketData
from data.time_utils import interval_to_minutes


def update_history(archive, days, end, export, progress_callback, close_times=False):
    cutoff = end - timedelta(days=days)
    bar = timedelta(minutes=interval_to_minutes(archive.interval))
    oldest = archive.timestamps[0].to_pydatetime()
    latest = archive.timestamps[-1].to_pydatetime()

    # Each export fetches whole days backwards from its own end time.
    ranges = []
    first = cutoff + bar if close_times else cutoff
    if first < oldest < end:
        ranges.append((ceil((oldest - cutoff) / timedelta(days=1)), oldest))
    if latest < end or not close_times:
        recent = ceil((end - latest) / timedelta(days=1))
        ranges.append((min(days, max(1, recent)), end))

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

        path = Path(folder) / "merged.npz"
        np.savez_compressed(path, data=data, tickers=archive.tickers, information=archive.information,
                            timestamps=timestamps, interval=archive.interval)
        path.replace(archive.path)
    return data
