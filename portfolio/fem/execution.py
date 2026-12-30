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


@dataclass(frozen=True)
class MarketQuotes:
    """Simulated midpoints and spread, or individual call quotes from an archive."""
    premiums: np.ndarray
    fee: float = 0.0
    spread: float = 0.0
    strikes: np.ndarray | None = None
    _quotes: tuple[np.ndarray, np.ndarray] | None = None
    bid_size: np.ndarray | None = None
    ask_size: np.ndarray | None = None
    quantity_step: float = 0.0
    cap_entry_fee: bool = False

    def __post_init__(self):
        if not np.isfinite(self.quantity_step) or self.quantity_step < 0:
            raise ValueError("The quantity increment must be nonnegative.")
        object.__setattr__(self, "premiums", np.asarray(self.premiums, dtype=float))

    @classmethod
    def from_chain(cls, chain, index_price, fee=0, quantity_step=0, fee_rate=None):
        """A decimal rate overrides the fixed USD fee and activates the premium cap."""
        if not np.isfinite(index_price) or index_price <= 0:
            raise ValueError("Provide a positive USD index price at entry.")
        if fee_rate is not None:
            fee = index_price * fee_rate
        calls = chain.calls.reindex(chain.strikes)
        prices = calls[["bid_price", "ask_price"]].to_numpy(dtype=float, na_value=np.nan)
        bid, ask = np.where(prices > 0, prices * index_price, np.nan).T
        if np.any(bid > ask) or np.isinf(prices).any():
            raise ValueError("Invalid or crossed call quotes.")
        sizes = calls[["bid_amount", "ask_amount"]].to_numpy(dtype=float, na_value=0)
        valid = np.isfinite(sizes) & (sizes > 0) & (prices > 0)
        bid_size, ask_size = np.where(valid, sizes, 0).T
        return cls((bid + ask) / 2, fee, strikes=chain.strikes, _quotes=(bid, ask), bid_size=bid_size, ask_size=ask_size,
                   quantity_step=quantity_step, cap_entry_fee=fee_rate is not None)

    def quantity_caps(self, maximum):
        """Buys take the ask and sales take the bid."""
        caps = np.full(2 * len(self.premiums), maximum)
        if self.strikes is not None:
            caps = np.minimum(caps, np.r_[self.ask_size, self.bid_size])
        if self.quantity_step:
            caps = np.floor(caps / self.quantity_step + 1e-10) * self.quantity_step
        return caps

    def valid_quantities(self, quantities):
        if not self.quantity_step:
            return True
        lots = quantities / self.quantity_step
        return np.allclose(lots, np.rint(lots), atol=1e-6, rtol=0)

    @property
    def bid(self):
        if self._quotes is not None:
            return self._quotes[0]
        return self.premiums * (1 - self.spread / 2)

    @property
    def ask(self):
        if self._quotes is not None:
            return self._quotes[1]
        return self.premiums * (1 + self.spread / 2)

    @property
    def reference_prices(self):
        # A one-sided trade uses its only price. Both directions are blocked if neither exists.
        if self._quotes is None:
            return self.premiums
        available = np.fmax(self.bid, self.ask)
        return np.where(np.isnan(self.premiums), np.nan_to_num(available), self.premiums)

    def entry_fees(self, prices):
        if self.cap_entry_fee:
            return np.minimum(self.fee, 0.125 * prices)
        return np.full_like(prices, self.fee, dtype=float)

    @property
    def charges(self):
        """Costs relative to the reference price, separately for buys and sales."""
        half_spread = np.nan_to_num(self.ask - self.bid) / 2
        buy = half_spread + self.entry_fees(self.ask)
        sell = half_spread + self.entry_fees(self.bid)
        # Absent quote sides already have a zero quantity limit.
        return np.nan_to_num(buy), np.nan_to_num(sell)

    def check_grid(self, basis):
        if self.strikes is not None and not np.array_equal(self.strikes, basis.strikes):
            raise ValueError("The payoff grid must match the option chain strikes.")

    def costs(self, quantities):
        q = np.asarray(quantities)
        if not self.valid_quantities(q):
            raise ValueError(f"Call quantities must be multiples of {self.quantity_step:g}.")
        if self._quotes is None:
            return entry_costs(q, self.premiums, self.fee, self.spread)
        buys, sales = q > 0, q < 0
        if np.isnan(self.ask[buys]).any() or np.isnan(self.bid[sales]).any():
            raise ValueError("Buying requires an ask and selling requires a bid.")
        exceeded = (q > self.ask_size + 1e-7) | (-q > self.bid_size + 1e-7)
        if exceeded.any():
            strike = self.strikes[exceeded][0]
            raise ValueError(f"Position exceeds displayed size at strike {strike:,.2f}.")
        buy_fees = self.entry_fees(self.ask[buys]) @ q[buys]
        sell_fees = self.entry_fees(self.bid[sales]) @ -q[sales]
        purchases = self.ask[buys] @ q[buys] + buy_fees
        proceeds = self.bid[sales] @ -q[sales] - sell_fees
        # The spread relative to a midpoint is unknown for any one-sided trade.
        traded = q != 0
        spread_cost = (self.ask - self.bid)[traded] @ np.abs(q[traded]) / 2
        return EntryCosts(purchases, proceeds, buy_fees + sell_fees, spread_cost)
