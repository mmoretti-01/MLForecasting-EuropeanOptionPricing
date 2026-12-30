"""Entry prices, available quantities and capital required for a static portfolio."""

from dataclasses import dataclass

import numpy as np

from .settlement import daily_expiry


@dataclass(frozen=True)
class EntryCosts:
    purchases: float
    proceeds: float
    fees: float
    spread_cost: float
    collateral: float = 0.
    short_spot_fee: float = 0.

    @property
    def net(self):
        return self.purchases - self.proceeds

    @property
    def budget_used(self):
        """Short proceeds stay locked. The reserve is refundable."""
        return self.purchases + self.collateral + self.short_spot_fee


@dataclass(frozen=True)
class InstrumentQuotes:
    """One option type in strike order. Prices are in USD."""
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray

    @classmethod
    def simulated(cls, premiums, spread):
        mid = np.asarray(premiums, dtype=float)
        size = np.full_like(mid, np.inf)
        return cls(mid * (1 - spread / 2), mid * (1 + spread / 2), size, size)

    @classmethod
    def from_chain(cls, options, strikes, index_price):
        rows = options.reindex(strikes)
        prices = rows[["bid_price", "ask_price"]].to_numpy(dtype=float, na_value=np.nan)
        sizes = rows[["bid_amount", "ask_amount"]].to_numpy(dtype=float, na_value=0)
        bid, ask = np.where(prices > 0, prices * index_price, np.nan).T
        if np.any(bid > ask) or np.isinf(prices).any():
            raise ValueError("Invalid or crossed option quotes.")
        valid = np.isfinite(sizes) & (sizes > 0) & (prices > 0)
        bid_size, ask_size = np.where(valid, sizes, 0).T
        return cls(bid, ask, bid_size, ask_size)

    @property
    def midpoint(self):
        return (self.bid + self.ask) / 2

    def caps(self, step, simulated_maximum=None):
        """Only simulated quotes need an artificial position limit."""
        sizes = np.r_[self.ask_size, self.bid_size]
        if simulated_maximum is not None:
            sizes = np.where(np.isinf(sizes), simulated_maximum, sizes)
        if step:
            sizes = np.floor(sizes / step + 1e-10) * step
        return sizes


@dataclass(frozen=True)
class MarketQuotes:
    calls: InstrumentQuotes
    puts: InstrumentQuotes | None = None
    spot: float | None = None
    fee: float = 0.
    spread: float = 0.
    strikes: np.ndarray | None = None
    quantity_step: float = 0.
    cap_entry_fee: bool = False
    spot_fee_rate: float = 0.
    delivery: bool | None = None

    def __post_init__(self):
        if not np.isfinite(self.quantity_step) or self.quantity_step < 0:
            raise ValueError("The quantity increment must be nonnegative.")
        if not np.isfinite(self.spot_fee_rate) or self.spot_fee_rate < 0:
            raise ValueError("The spot fee rate must be nonnegative.")

    @classmethod
    def simulated(cls, calls, puts=None, spot=None, fee=0., spread=0., quantity_step=0., spot_fee_rate=0.):
        calls = InstrumentQuotes.simulated(calls, spread)
        puts = InstrumentQuotes.simulated(puts, spread) if puts is not None else None
        return cls(calls, puts, spot, fee, spread, quantity_step=quantity_step, spot_fee_rate=spot_fee_rate)

    @classmethod
    def from_chain(cls, chain, index_price, fee=0., quantity_step=0., fee_rate=None, spot_fee_rate=0.):
        """Convert both sides at the entry index. A percentage fee activates the premium cap."""
        if not np.isfinite(index_price) or index_price <= 0:
            raise ValueError("Provide a positive USD index price at entry.")
        if fee_rate is not None:
            fee = index_price * fee_rate
        calls = InstrumentQuotes.from_chain(chain.calls, chain.strikes, index_price)
        puts = InstrumentQuotes.from_chain(chain.puts, chain.strikes, index_price)
        return cls(calls, puts, index_price, fee, strikes=chain.strikes, quantity_step=quantity_step,
                   cap_entry_fee=fee_rate is not None, spot_fee_rate=spot_fee_rate, delivery=not daily_expiry(chain.expiry))

    def valid_quantities(self, quantities):
        if not self.quantity_step:
            return True
        lots = np.asarray(quantities)[:2 * len(self.calls.bid)] / self.quantity_step
        return np.allclose(lots, np.rint(lots), atol=1e-6, rtol=0)

    def entry_fees(self, prices):
        if self.cap_entry_fee:
            return np.minimum(self.fee, 0.125 * prices)
        return np.full_like(prices, self.fee, dtype=float)

    def execution_prices(self):
        """Effective buy and sell prices in the column order of basis.A."""
        if self.puts is None or self.spot is None:
            raise ValueError("Provide put quotes and spot for joint execution.")
        ask = np.r_[self.calls.ask, self.puts.ask]
        bid = np.r_[self.calls.bid, self.puts.bid]
        buys = np.r_[ask + self.entry_fees(ask), self.spot * (1 + self.spot_fee_rate)]
        sales = np.r_[bid - self.entry_fees(bid), self.spot * (1 - self.spot_fee_rate)]
        return buys, sales

    def check_grid(self, basis):
        if self.delivery is not None and self.delivery != basis.delivery:
            raise ValueError("Use PayoffBasis.from_chain(chain) to match the applicable delivery charges.")
        if self.strikes is not None and not np.array_equal(self.strikes, basis.strikes):
            raise ValueError("The payoff grid must match the option chain strikes.")

    def costs(self, quantities):
        """Net signed trades by instrument before charging fees and spread."""
        q = np.asarray(quantities, dtype=float)
        n = len(self.calls.bid)
        if not self.valid_quantities(q):
            raise ValueError(f"Option quantities must be multiples of {self.quantity_step:g}.")
        if q.shape == (n,):
            return self.option_costs(self.calls, q)
        if q.shape != (2*n + 1,) or self.puts is None or self.spot is None:
            raise ValueError("Provide one quantity per call and put, followed by the spot quantity.")

        calls = self.option_costs(self.calls, q[:n])
        puts = self.option_costs(self.puts, q[n:-1])
        purchase = self.spot * max(q[-1], 0.)
        short = self.spot * max(-q[-1], 0.)
        spot_fee = self.spot_fee_rate * (purchase + short)
        return EntryCosts(calls.purchases + puts.purchases + purchase * (1 + self.spot_fee_rate),
                          calls.proceeds + puts.proceeds + short * (1 - self.spot_fee_rate),
                          calls.fees + puts.fees + spot_fee, calls.spread_cost + puts.spread_cost,
                          collateral=short, short_spot_fee=short * self.spot_fee_rate)

    def option_costs(self, quotes, q):
        buys, sales = q > 0, q < 0
        if np.isnan(quotes.ask[buys]).any() or np.isnan(quotes.bid[sales]).any():
            raise ValueError("Buying requires an ask and selling requires a bid.")
        if np.any(q > quotes.ask_size + 1e-7) or np.any(-q > quotes.bid_size + 1e-7):
            raise ValueError("Option position exceeds displayed size.")
        buy_fees = self.entry_fees(quotes.ask[buys]) @ q[buys]
        sell_fees = self.entry_fees(quotes.bid[sales]) @ -q[sales]
        purchases = quotes.ask[buys] @ q[buys] + buy_fees
        proceeds = quotes.bid[sales] @ -q[sales] - sell_fees
        # The midpoint spread cost is unknown for one-sided trades.
        traded = q != 0
        spread_cost = (quotes.ask - quotes.bid)[traded] @ np.abs(q[traded]) / 2
        return EntryCosts(purchases, proceeds, buy_fees + sell_fees, spread_cost)

    @property
    def reference_prices(self):
        """Reference for the current call-only solver, including one-sided quotes."""
        available = np.fmax(self.calls.bid, self.calls.ask)
        return np.where(np.isnan(self.calls.midpoint), np.nan_to_num(available), self.calls.midpoint)

    @property
    def charges(self):
        half_spread = np.nan_to_num(self.calls.ask - self.calls.bid) / 2
        buy = half_spread + self.entry_fees(self.calls.ask)
        sell = half_spread + self.entry_fees(self.calls.bid)
        return np.nan_to_num(buy), np.nan_to_num(sell)
