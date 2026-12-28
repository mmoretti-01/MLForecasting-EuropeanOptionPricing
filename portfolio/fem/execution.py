"""Entry costs for net call positions at each strike."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EntryCosts:
    purchases: float
    proceeds: float
    fees: float
    spread_cost: float

    @property
    def net(self):
        return self.purchases - self.proceeds


def execution_charge(premiums, fee, spread):
    """Charge per call on either side. The full spread is a fraction of midpoint."""
    return fee + np.asarray(premiums) * spread / 2


def entry_costs(quantities, premiums, fee=0, spread=0):
    """Purchases and proceeds already include fees and half the spread."""
    mid = np.asarray(premiums)
    charge = execution_charge(mid, fee, spread)
    purchases = (mid + charge) @ np.maximum(quantities, 0)
    proceeds = (mid - charge) @ np.maximum(-np.asarray(quantities), 0)
    fees = fee * np.abs(quantities).sum()
    spread_cost = (mid * spread / 2) @ np.abs(quantities)
    return EntryCosts(purchases, proceeds, fees, spread_cost)
