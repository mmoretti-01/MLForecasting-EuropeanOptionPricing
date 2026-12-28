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
