"""Public Deribit BTC option quotes. Premiums stay in BTC and strikes in USD."""

import pandas as pd
import requests


PUBLIC_URL = "https://www.deribit.com/api/v2/public"
HISTORY_URL = "https://history.deribit.com/api/v2/public"


def public_data(method, url=PUBLIC_URL, **params):
    response = requests.get(f"{url}/{method}", params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise ValueError(payload["error"]["message"])
    return payload["result"]


def option_chain(instruments, summaries):
    contracts = pd.DataFrame(instruments)
    quotes = pd.DataFrame(summaries)
    fields = ["instrument_name", "expiration_timestamp", "strike", "option_type", "contract_size",
              "min_trade_amount", "quote_currency", "settlement_currency", "price_index"]
    chain = quotes.merge(contracts[fields], on=["instrument_name", "quote_currency"], validate="one_to_one")
    chain["snapshot_utc"] = pd.to_datetime(chain.pop("creation_timestamp"), unit="ms", utc=True)
    chain["expiry_utc"] = pd.to_datetime(chain.pop("expiration_timestamp"), unit="ms", utc=True)
    return chain.sort_values(["expiry_utc", "strike", "option_type"]).reset_index(drop=True)


def fetch_btc_options():
    instruments = public_data("get_instruments", currency="BTC", kind="option", expired="false")
    summaries = public_data("get_book_summary_by_currency", currency="BTC", kind="option")
    return option_chain(instruments, summaries)


def trade_rows(start_ms, end_ms, url):
    """Repeat the last millisecond on the next page, then deduplicate by trade ID."""
    rows = []
    while start_ms <= end_ms:
        result = public_data("get_last_trades_by_currency_and_time", url, currency="BTC", kind="option",
                             start_timestamp=start_ms, end_timestamp=end_ms, count=1000, sorting="asc")
        rows.extend(result["trades"])
        if not result["has_more"]:
            break
        if not result["trades"] or rows[-1]["timestamp"] <= start_ms:
            raise ValueError("Trade history pagination stalled. The incomplete day was not saved.")
        start_ms = rows[-1]["timestamp"]
    return rows


def fetch_btc_trades(day):
    """Retrieve reported BTC option trades for one UTC calendar day."""
    start = pd.to_datetime(day, utc=True).normalize()
    end = min(start + pd.Timedelta(days=1), pd.Timestamp.now(tz="UTC"))
    if end <= start:
        raise ValueError("Choose a date in the past.")
    url = HISTORY_URL if start.date() < pd.Timestamp.now(tz="UTC").date() else PUBLIC_URL
    trades = pd.DataFrame(trade_rows(int(start.timestamp() * 1000), int(end.timestamp() * 1000) - 1, url))
    if trades.empty:
        return trades
    trades["trade_utc"] = pd.to_datetime(trades["timestamp"], unit="ms", utc=True)
    trades["option_type"] = trades.instrument_name.str[-1].map({"C": "call", "P": "put"})
    return trades.drop_duplicates(["instrument_name", "trade_id"])


def fetch_delivery_prices(coin, start, end):
    """Deribit gives one USD delivery price per date for the selected index."""
    prices = {}
    while start < end:
        stop = min(start + pd.Timedelta(days=900), end)
        result = public_data("get_delivery_prices", index_name=f"{coin.lower()}_usd", count=1000,
                             start_timestamp=int(start.timestamp() * 1000), end_timestamp=int(stop.timestamp() * 1000))
        for row in result["data"]:
            price = float(row["delivery_price"])
            if 0 < price < float("inf"):
                prices[row["date"]] = price
        start = stop
    return prices
