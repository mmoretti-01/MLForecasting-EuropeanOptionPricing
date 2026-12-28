"""Reconstruct the 08:00 UTC Deribit option chain from ten minutes of ticker updates."""

from datetime import datetime
import json

import pandas as pd
import requests

from data.option_data import REPLAY_MINUTES


REPLAY_URL = "https://api.tardis.dev/v1/data-feeds/deribit"


def option_row(ticker, received, cutoff):
    """Match the columns of the original Tardis options_chain CSV."""
    symbol = ticker["instrument_name"]
    _, expiry, strike, side = symbol.split("-")
    expiration = pd.to_datetime(expiry, format="%d%b%y", utc=True) + pd.Timedelta(hours=8)
    greeks = ticker.get("greeks") or {}
    return {
        "exchange": "deribit", "symbol": symbol,
        "timestamp": pd.Timestamp(ticker["timestamp"], unit="ms", tz="UTC"),
        "local_timestamp": received, "snapshot_utc": cutoff,
        "type": "call" if side == "C" else "put",
        "strike_price": float(strike.replace("d", ".")), "expiration": expiration,
        "bid_price": ticker.get("best_bid_price") or None, "bid_amount": ticker.get("best_bid_amount"),
        "ask_price": ticker.get("best_ask_price") or None, "ask_amount": ticker.get("best_ask_amount"),
        **{key: ticker.get(key) for key in ("open_interest", "last_price", "mark_price", "mark_iv", "bid_iv", "ask_iv", "underlying_index", "underlying_price")},
        **{key: greeks.get(key) for key in ("delta", "gamma", "vega", "theta", "rho")},
    }


def snapshot_from_replay(lines, coin, cutoff, progress_callback=None):
    """Keep only the newest complete ticker for each inverse option."""
    start = cutoff - pd.Timedelta(minutes=REPLAY_MINUTES)
    start_ms, end_ms = start.value // 1_000_000, cutoff.value // 1_000_000
    start, cutoff_time = start.to_pydatetime(), cutoff.to_pydatetime()
    prefix = f"{coin}-".encode()
    latest = {}
    next_report = 0
    for line in lines:
        if prefix not in line:
            continue
        local_time, message = line.split(b" ", 1)
        received = datetime.fromisoformat(local_time.decode())
        if not start <= received < cutoff_time:
            continue
        if progress_callback and received.timestamp() >= next_report:
            fraction = (received - start).total_seconds() / (60 * REPLAY_MINUTES)
            progress_callback(fraction, f"{received:%H:%M:%S} UTC · {len(latest):,} contracts")
            next_report = received.timestamp() + 15

        ticker = json.loads(message).get("params", {}).get("data", {})
        symbol = ticker.get("instrument_name", "")
        if not symbol.startswith(f"{coin}-") or not symbol.endswith(("-C", "-P")) or symbol.count("-") != 3:
            continue
        timestamp = ticker["timestamp"]
        if not start_ms <= timestamp <= end_ms:
            continue
        if symbol not in latest or timestamp >= latest[symbol][0]["timestamp"]:
            latest[symbol] = ticker, received

    rows = [option_row(ticker, received, cutoff) for ticker, received in latest.values()]
    quotes = pd.DataFrame(rows)
    if not quotes.empty:
        quotes = quotes[quotes.expiration > cutoff]
    if quotes.empty:
        raise ValueError(f"No active {coin} options in the ten minutes before {cutoff}.")
    return quotes.sort_values(["expiration", "strike_price", "type"]).reset_index(drop=True)


def fetch_snapshot(coin, day, progress_callback=None):
    date = pd.to_datetime(day, utc=True).normalize()
    if date.day != 1 or date >= pd.Timestamp.now(tz="UTC").normalize():
        raise ValueError("Choose a completed first day of a month for the free archive.")
    cutoff = date + pd.Timedelta(hours=8)
    start = cutoff - pd.Timedelta(minutes=REPLAY_MINUTES)
    params = {"from": start.strftime("%Y-%m-%dT%H:%M:%S.000Z"), "sliceSize": REPLAY_MINUTES,
              "filters": json.dumps([{"channel": "ticker"}])}
    with requests.get(REPLAY_URL, params=params, headers={"Accept-Encoding": "gzip"}, stream=True, timeout=60) as response:
        response.raise_for_status()
        if int(response.headers.get("x-slice-size", REPLAY_MINUTES)) != REPLAY_MINUTES:
            raise ValueError("Tardis returned an incomplete replay window.")
        return snapshot_from_replay(response.iter_lines(chunk_size=65536), coin, cutoff, progress_callback)
