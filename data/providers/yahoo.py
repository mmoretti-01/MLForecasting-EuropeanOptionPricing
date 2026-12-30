from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from data.archive.merge import save_candles, update_history
from data.market_data import MarketData
from data.stock_time import close_times, schedule
from data.time_utils import interval_to_minutes

INFORMATION = ("Open", "High", "Low", "Close", "Volume")
DATA_FILE = Path(__file__).resolve().parents[1] / "local" / "stock_data.npz"


def fetch_prices(ticker="AAPL", period="5d", interval="1h", start=None, end=None):
    ticker_data = yf.Ticker(ticker)
    if start is None and end is None:
        return ticker_data.history(period=period, interval=interval)
    return ticker_data.history(start=start, end=end, interval=interval)


def export_price_array(tickers=("AAPL",), period="5d", interval="1h", days=None, output=DATA_FILE, progress_callback=None, end=None):
    """Fetch OHLCV history and save it as a labeled 3D NumPy array."""
    if isinstance(tickers, str):
        tickers = (tickers,)
    tickers = tuple(tickers)

    histories = {}
    completed = 0
    if days is not None:
        end = end or datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        chunk_days = 7 if interval == "1m" else days
        chunks_per_ticker = (days + chunk_days - 1) // chunk_days
        total_steps = len(tickers) * chunks_per_ticker
    else:
        total_steps = len(tickers)

    for ticker in tickers:
        if days is None:
            history = fetch_prices(ticker, period=period, interval=interval)
        else:
            chunks = []
            chunk_start = start
            ticker_chunk = 0
            while chunk_start < end:
                chunk_end = min(chunk_start + timedelta(days=chunk_days), end)
                chunk = fetch_prices(ticker, interval=interval, start=chunk_start, end=chunk_end)
                if chunk.empty and ((schedule().open >= chunk_start) & (schedule().close <= chunk_end)).any():
                    raise ValueError(f"No data returned for {ticker} during a trading session. Existing archive preserved.")
                chunks.append(chunk)
                completed += 1
                ticker_chunk += 1
                if progress_callback:
                    progress_callback(completed / total_steps, f"Fetched {ticker} data chunk {ticker_chunk} of {chunks_per_ticker}")
                chunk_start = chunk_end
            history = pd.concat(chunks)
            history = history[~history.index.duplicated(keep="last")]

        if history.empty:
            raise ValueError(f"No data returned for {ticker}. Existing archive preserved.")
        history.index = close_times(history.index, interval_to_minutes(interval))
        history = history[history.index <= (end or datetime.now(timezone.utc))]
        histories[ticker] = history
        if days is None:
            completed += 1
            if progress_callback:
                progress_callback(completed / total_steps, f"Fetched {ticker} data")

    timestamps = sorted(set().union(*(history.index for history in histories.values())))
    timestamp_index = np.asarray([timestamp.isoformat() for timestamp in timestamps])

    # Array layout: data[stock_index, information_index, time_index].
    # Example: data[0, 3, :] is the first stock's Close values over time.
    data = np.full((len(tickers), len(INFORMATION), len(timestamps)), np.nan)
    for stock_index, ticker in enumerate(tickers):
        aligned = histories[ticker].reindex(timestamps).reindex(columns=INFORMATION)
        data[stock_index] = aligned.to_numpy(dtype=float).T

    save_candles(output, data, tickers, INFORMATION, timestamp_index, interval, stocks=True)
    return data


def update_price_array(tickers=("AAPL",), days=30, interval="1h", output=DATA_FILE, progress_callback=None):
    tickers = (tickers,) if isinstance(tickers, str) else tuple(tickers)
    output = Path(output)
    if not output.exists():
        return export_price_array(tickers=tickers, days=days, interval=interval, output=output, progress_callback=progress_callback)

    archive = MarketData(output)
    if not archive.stocks or archive.legacy_stock or archive.tickers != list(tickers) or archive.interval != interval:
        print("Stock archive settings changed; downloading the configured history again.")
        return export_price_array(tickers=tickers, days=days, interval=interval, output=output, progress_callback=progress_callback)

    end = datetime.now(timezone.utc)
    return update_history(archive, days, end, export_price_array, progress_callback)


if __name__ == "__main__":
    array = export_price_array(tickers=("AAPL", "MSFT"))
    print(f"Saved array with shape {array.shape} to {DATA_FILE}")
