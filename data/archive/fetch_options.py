"""Add missing historical snapshots without rewriting earlier days."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from data.providers.deribit import fetch_delivery_prices
from data.providers.tardis import fetch_snapshot


def missing_days(archive, start, end):
    days = pd.date_range(start, end, freq="MS")
    return [day for day in days if not archive.path(day).exists()]


def update_options(archive, start, end, progress_callback=None, minutes=1):
    days = missing_days(archive, start, end)
    archive.folder.mkdir(parents=True, exist_ok=True)
    for i, day in enumerate(days):
        def report(fraction, message):
            if progress_callback:
                progress_callback((i + fraction) / len(days), f"{archive.coin} · {day:%Y-%m-%d} · {message}")

        report(0, "Requesting ticker replay…")
        quotes = fetch_snapshot(archive.coin, day, report, minutes)
        # An interrupted write must never appear as an archived day.
        with TemporaryDirectory(dir=archive.folder) as temp:
            path = Path(temp) / "snapshot.parquet"
            quotes.to_parquet(path, engine="pyarrow", index=False)
            path.replace(archive.path(day))
        report(1, f"Saved {len(quotes):,} contracts")
    return len(days)


def update_delivery_prices(archive):
    prices = archive.delivery_prices()
    start = archive.timestamps.min().normalize()
    prices.update(fetch_delivery_prices(archive.coin, start, pd.Timestamp.now(tz="UTC")))
    path = archive.delivery_file
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(prices, indent=2, sort_keys=True))
    temporary.replace(path)
    return len(prices)
