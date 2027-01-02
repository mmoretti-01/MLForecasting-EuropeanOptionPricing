"""Select displayed bars after computing any rolling indicators."""

import pandas as pd


def visible_slice(timestamps, dates):
    if dates is None:
        result = slice(0, len(timestamps))
    else:
        start, end = (pd.to_datetime(value, utc=True) for value in dates)
        result = slice(timestamps.searchsorted(start, side="left"),
                       timestamps.searchsorted(end, side="right"))
    if result.start >= result.stop:
        raise ValueError("No saved bars in this period. Choose a longer period or update the archive.")
    return result
