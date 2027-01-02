"""Look up expiry data only after portfolio construction."""

import pandas as pd

from data.option_data import OptionData
from data.providers.binance import DATA_FILE
from portfolio.fem.settlement import settle
from .fem_market import archived_close


def historical_outcome(setup, result):
    coin, expiry = setup.coin, setup.expiry
    if expiry > pd.Timestamp.now(tz="UTC"):
        return None, False

    price = OptionData(coin).delivery_price(expiry)
    official = price is not None
    if not official and DATA_FILE.exists():
        close = archived_close(coin + "USDT", expiry, DATA_FILE.stat().st_mtime_ns)
        if close and close[0] == expiry:
            price = close[1]
    if price is None:
        return None, False

    # Deribit BTC and ETH daily expiries are exempt from the delivery fee.
    outcome = settle(setup.basis.strikes, result, price, daily=not setup.basis.delivery)
    return outcome, official
