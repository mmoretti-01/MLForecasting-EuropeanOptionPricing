"""USD outcome of holding net inverse call positions to expiry."""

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
    intrinsic = np.maximum(price - strikes, 0)
    profit = portfolio.quantities @ intrinsic - portfolio.costs.net
    fees = np.minimum(0.00015 * price, 0.125 * intrinsic)
    delivery = 0.0 if daily else np.abs(portfolio.quantities) @ fees
    return Settlement(price, profit, delivery)
