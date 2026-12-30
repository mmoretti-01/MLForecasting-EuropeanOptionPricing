"""USD outcome of holding calls, puts and spot to expiry."""

from dataclasses import dataclass

import numpy as np


DELIVERY_RATE = 0.00015
PREMIUM_CAP = 0.125


def daily_expiry(expiry):
    """Historical approximation for BTC and ETH inverse options."""
    return expiry.weekday() != 4


def delivery_charge(price, intrinsic):
    return np.minimum(DELIVERY_RATE * price, PREMIUM_CAP * intrinsic)


@dataclass(frozen=True)
class Settlement:
    price: float
    profit_before_delivery: float
    delivery_fee: float

    @property
    def profit(self):
        return self.profit_before_delivery - self.delivery_fee


def settle(strikes, portfolio, price, daily):
    calls = np.maximum(price - strikes, 0)
    puts = np.maximum(strikes - price, 0)
    payoff = portfolio.calls @ calls + portfolio.puts @ puts + portfolio.spot * price

    def fee(q, intrinsic):
        return np.abs(q) @ delivery_charge(price, intrinsic)

    delivery = 0.0 if daily else fee(portfolio.calls, calls) + fee(portfolio.puts, puts)
    return Settlement(price, payoff - portfolio.costs.net, delivery)
