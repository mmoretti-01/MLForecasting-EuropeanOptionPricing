from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data.market_data import MarketData
from ._time_axis import trading_time_positions
from ._period import visible_slice


PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_DIR / "data" / "local" / "stock_data.npz"
PLOT_DIR = PROJECT_DIR / "plots" / "results"


def _plot(tickers, information, title, normalize=False, data_file=DATA_FILE, compress_gaps=True, dates=None):
    market = MarketData(data_file)
    rows = visible_slice(market.timestamps, dates)
    timestamps = market.timestamps[rows]

    series = []
    for stock_number, ticker in enumerate(tickers):
        candles = market.candles(ticker).iloc[rows]
        for info_number, field in enumerate(information):
            values = candles[field].to_numpy()
            valid = np.isfinite(values)
            if not valid.any() or (normalize and values[valid.argmax()] == 0):
                raise ValueError(f"No usable {field} for {ticker} in this period.")
            if normalize:
                values = values / values[valid.argmax()] * 100
            series.append((stock_number, info_number, f"{ticker} · {field}", values))

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150, layout="constrained")
    positions = trading_time_positions(ax, timestamps, compress_gaps)
    line_styles = ["-", "--", ":", "-."]
    for stock_number, info_number, label, values in series:
        ax.plot(positions, values, color=f"C{stock_number}", linestyle=line_styles[info_number],
                linewidth=1.8, label=label)

    ax.set_title(title, fontsize=16, pad=14)
    ax.set_xlabel("Observed bars (UTC; gaps compressed)" if compress_gaps else "Elapsed time (UTC)", fontsize=11)
    ax.set_ylabel("Index (first value = 100)" if normalize else "Price", fontsize=11)
    ax.grid(True, color="0.88", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=9)
    ax.legend(loc="upper right", frameon=True, fancybox=True, fontsize=9)

    plot_file = PLOT_DIR / f"{title.lower().replace(' ', '_')}.png"
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return plot_file


def plot_stock(ticker, information="Close", data_file=DATA_FILE, compress_gaps=True, dates=None):
    """Plot one information series for one stock."""
    return _plot([ticker], [information], f"{ticker} {information}", data_file=data_file, compress_gaps=compress_gaps, dates=dates)


def compare_stocks(tickers, information="Close", data_file=DATA_FILE, compress_gaps=True, dates=None):
    """Compare one information series across stocks, rebased to 100."""
    return _plot(tickers, [information], f"Compare {information}", normalize=True, data_file=data_file, compress_gaps=compress_gaps, dates=dates)


def plot_high_low(ticker, data_file=DATA_FILE, compress_gaps=True, dates=None):
    """Plot a stock's High and Low values together."""
    return _plot([ticker], ["High", "Low"], f"{ticker} High and Low", data_file=data_file, compress_gaps=compress_gaps, dates=dates)
