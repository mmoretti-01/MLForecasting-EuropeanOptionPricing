"""Regular US equity sessions. All public timestamps are UTC candle closes."""

from functools import lru_cache
from math import ceil

import pandas as pd


@lru_cache
def schedule():
    import exchange_calendars as xc
    return xc.get_calendar("XNYS").schedule


def bars_per_session(minutes):
    return ceil(390 / minutes)


def close_times(index, minutes):
    """Yahoo labels daily bars by date and intraday bars by opening time."""
    days = index.tz_localize(None).normalize()
    closes = pd.DatetimeIndex(schedule().close.reindex(days))
    if minutes == 1440:
        return closes
    starts = index.tz_localize("America/New_York") if index.tz is None else index
    ends = starts.tz_convert("UTC") + pd.Timedelta(minutes=minutes)
    return ends.where(ends < closes, closes)


def sessions_before(timestamp, count):
    sessions = schedule()
    day = timestamp.tz_localize(None).normalize()
    i = sessions.index.get_loc(day)
    if i < count:
        raise ValueError("Training history extends before the available trading calendar.")
    earlier = sessions.iloc[i - count]
    if timestamp == sessions.close.iloc[i]:
        return earlier.close
    return min(earlier.open + (timestamp - sessions.open.iloc[i]), earlier.close)


def forecast_end(origin, bars, minutes):
    """Count actual tradable bars, including a shortened last bar on hourly grids."""
    sessions = schedule().loc[str(origin.date()):]
    step = pd.Timedelta(minutes=minutes)
    for session in sessions.itertuples():
        start = max(origin, session.open)
        count = ceil((session.close - start) / step)
        if bars <= count:
            return min(start + bars * step, session.close)
        bars -= count
    raise ValueError("Forecast extends beyond the available trading calendar.")
