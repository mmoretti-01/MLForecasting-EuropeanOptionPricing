"""Piecewise linear profit at expiry for nonnegative underlying prices."""

from dataclasses import dataclass
from math import inf

import numpy as np


@dataclass
class ProfitProfile:
    """Increasing breakpoints starting at zero, P&L there and slope after the last point."""
    spots: np.ndarray
    profits: np.ndarray
    final_slope: float = 0.0

    def _nodes(self):
        """Insert zero crossings so each interval has just one sign."""
        values = np.where(np.abs(self.profits) < 1e-10, 0.0, self.profits)
        nodes = [(self.spots[0], values[0])]
        for spot, profit in zip(self.spots[1:], values[1:]):
            left, previous = nodes[-1]
            if previous * profit < 0:
                root = left - previous * (spot - left) / (profit - previous)
                nodes.append((root, 0.0))
            nodes.append((spot, profit))

        spot, profit = nodes[-1]
        if profit * self.final_slope < 0:
            nodes.append((spot - profit / self.final_slope, 0.0))
        return nodes

    def break_even_ranges(self):
        """Merge consecutive zero nodes. Equal endpoints denote an isolated root."""
        ranges = []
        previous_zero = False
        for spot, profit in self._nodes():
            if profit == 0:
                if previous_zero:
                    ranges[-1] = (ranges[-1][0], spot)
                else:
                    ranges.append((spot, spot))
            previous_zero = profit == 0

        if previous_zero and self.final_slope == 0:
            ranges[-1] = (ranges[-1][0], inf)
        return ranges

    def outcome_probabilities(self, distribution):
        """Return profit, loss and break-even probabilities for a continuous price forecast."""
        spots, profits = np.array(self._nodes()).T
        mass = np.diff(distribution.cdf(np.r_[spots, inf]))
        # Midpoint P&L gives the sign between nodes. Beyond the last root use the slope.
        tail = profits[-1] if profits[-1] != 0 else self.final_slope
        signs = np.r_[profits[:-1] + profits[1:], tail]
        return mass[signs > 0].sum(), mass[signs < 0].sum(), mass[signs == 0].sum()

    def tail_risk(self, forecast, confidence=0.95):
        """Value at Risk and Expected Shortfall of loss = -P&L under a continuous forecast."""
        if not 0 < confidence < 1:
            raise ValueError("Confidence must lie between zero and one.")

        # A loss above v is a negative outcome for the shifted profile P&L + v.
        distribution = forecast.distribution
        losses = -np.asarray(self.profits)
        low, high = min(losses), max(losses)
        if self.final_slope:
            # Beyond this price there is too little probability to move either bound.
            price = max(self.spots[-1], distribution.ppf(1 - min(confidence, 1 - confidence) / 2))
            last = losses[-1] - self.final_slope * (price - self.spots[-1])
            low, high = min(low, last), max(high, last)

        # Find the smallest v for which Pr(loss <= v) reaches the confidence level.
        for _ in range(60):
            v = (low + high) / 2
            if v == low or v == high:
                break
            shifted = ProfitProfile(self.spots, v - losses, self.final_slope)
            _, above, _ = shifted.outcome_probabilities(distribution)
            if above > 1 - confidence:
                low = v
            else:
                high = v

        # Flat regions can put a positive probability exactly at the cutoff.
        nearest = losses[np.argmin(abs(losses - high))]
        var = nearest if abs(nearest - high) < 1e-9 else high
        if var == 0:
            var = 0.0
        shifted = ProfitProfile(self.spots, var - losses, self.final_slope)
        spots, profits = np.array(shifted._nodes()).T
        excess = np.maximum(-profits, 0)
        # On each interval the excess equals its left height plus slope times distance.
        mass, first, _ = forecast.interval_moments(np.r_[spots, inf])
        tail_slope = -self.final_slope if excess[-1] > 0 else max(0, -self.final_slope)
        slopes = np.r_[np.diff(excess) / np.diff(spots), tail_slope]
        mean_excess = excess @ mass + slopes @ (first - spots * mass)
        return var, var + mean_excess / (1 - confidence)
