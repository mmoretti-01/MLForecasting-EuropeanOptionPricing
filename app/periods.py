"""Shared UTC period presets for market charts."""

import pandas as pd


PERIODS = {
    "Last day": pd.DateOffset(days=1),
    "Last week": pd.DateOffset(weeks=1),
    "Last month": pd.DateOffset(months=1),
    "Last year": pd.DateOffset(years=1),
    "Last 5 years": pd.DateOffset(years=5),
    "All": None,
}


def period_dates(period, archive_end):
    """Anchor presets to the latest saved bar, in UTC."""
    offset = PERIODS[period]
    if offset is None:
        return None
    end = pd.to_datetime(archive_end, utc=True)
    return end - offset, end
