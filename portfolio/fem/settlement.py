"""USD outcome of holding calls, puts and spot to expiry."""

from dataclasses import dataclass

import numpy as np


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
        return np.abs(q) @ np.minimum(0.00015 * price, 0.125 * intrinsic)

    delivery = 0.0 if daily else fee(portfolio.calls, calls) + fee(portfolio.puts, puts)
    return Settlement(price, payoff - portfolio.costs.net, delivery)
