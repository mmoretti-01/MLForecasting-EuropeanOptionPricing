"""Run independent fixed-limit portfolios and hold each to expiry."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from data.option_data import OptionChain
from ml.config import ForecastConfig
from ml.datasets.features import ewma_variance
from ml.train_models import run_forecast
from portfolio.fem import ForecastMoments, MarketQuotes, PayoffBasis, TradingLimits, optimise
from portfolio.fem.settlement import settle
from portfolio.forecasts import LognormalForecast


@dataclass(frozen=True)
class BacktestSettings:
    minimum: int
    preferred: int
    maximum: int
    limits: TradingLimits
    fee: float
    step: float
    volatility: ForecastConfig | str | None = None
    returns: ForecastConfig | None = None
    fee_rate: float | None = None
    spot_fee_rate: float = 0.

    def choose_expiry(self, entry, expiries):
        day = pd.Timedelta(days=1)
        candidates = [t for t in expiries if self.minimum <= (t - entry) / day <= self.maximum]
        if not candidates:
            raise ValueError("No expiry within the selected range.")
        target = entry + self.preferred * day
        return min(candidates, key=lambda t: (abs(t - target), t))


def prediction(config, market, chain):
    run = run_forecast(config, market, chain.timestamp, chain.expiry, include_actual=False)
    values = run.latest_forecast.predictions
    if config.selected_model not in values:
        raise ValueError(f"No valid forecast from {config.selected_model}.")
    return values[config.selected_model]


def historical_volatility(model, market, ticker, chain):
    """Return volatility over the actual expiry horizon, using completed candles."""
    step = pd.Timedelta(days=1) / market.bars_per_day
    bars, remainder = divmod(chain.time_to_expiry, step)
    if remainder or not bars:
        raise ValueError("Expiry must cover a whole number of bars.")
    start = chain.timestamp - chain.time_to_expiry if model == "persistence" else None
    prices = market.close(ticker).loc[start:chain.timestamp].to_numpy()
    if len(prices) < 2 or (model == "persistence" and len(prices) != bars + 1):
        raise ValueError("Insufficient history for trailing volatility.")
    returns = np.diff(np.log(prices))
    if model == "persistence":
        return np.linalg.norm(returns)
    return np.sqrt(ewma_variance(returns, market.bars_per_day)[-1] * bars)


def no_trade_reason(basis, quotes, moments, limits):
    """Relax only the lot size, then also remove the entry fee. Keep the bid and ask."""
    continuous = replace(quotes, quantity_step=0.)
    try:
        if optimise(basis, continuous, moments, limits).expected_profit > 1e-6:
            return "Removing the lot step allows positive expected P&L."
        if (quotes.fee or quotes.spot_fee_rate) and optimise(basis, replace(continuous, fee=0., spot_fee_rate=0.), moments, limits).expected_profit > 1e-6:
            return "With continuous sizing, expected P&L becomes positive only after removing fees."
    except ValueError:
        return "No trade. Could not evaluate relaxed limits."
    return "No positive edge at these quotes and limits even without fees or lot steps."


def construct_portfolio(chain, market, ticker, settings):
    entry = market.close_at(ticker, chain.timestamp)
    if not entry or entry[0] != chain.timestamp:
        raise ValueError(f"No exact {ticker} close at entry.")
    spot = entry[1]
    basis = PayoffBasis.from_strikes(chain.strikes)
    quotes = MarketQuotes.from_chain(chain, spot, settings.fee, settings.step, settings.fee_rate, settings.spot_fee_rate)
    years = chain.time_to_expiry / pd.Timedelta(days=365)
    mean = chain.forward
    if settings.returns:
        mean = spot * (1 + prediction(settings.returns, market, chain))
    if settings.volatility in ("persistence", "ewma"):
        volatility = historical_volatility(settings.volatility, market, ticker, chain) / np.sqrt(years)
    elif settings.volatility:
        volatility = prediction(settings.volatility, market, chain) / np.sqrt(years)
    else:
        implied = chain.forward_and_atm_iv()
        volatility = implied[1] if implied else None
    if not mean or not volatility or min(mean, volatility) <= 0 or not np.isfinite([mean, volatility]).all():
        raise ValueError("Missing or invalid terminal mean or volatility.")
    forecast = LognormalForecast(mean, volatility, years)
    moments = ForecastMoments.from_forecast(basis, forecast)
    result = optimise(basis, quotes, moments, settings.limits)
    reason = None if result.quantities.any() else no_trade_reason(basis, quotes, moments, settings.limits)
    return result, reason


def run_backtest(archive, market, settings, progress=None):
    dates = archive.timestamps
    ticker = archive.coin + "USDT"
    rows = []
    for i, entry in enumerate(dates):
        if progress:
            progress(i / len(dates), f"Observation {i + 1} of {len(dates)} · {entry:%Y-%m-%d}")
        row = {"Entry": entry}
        rows.append(row)
        try:
            quotes = archive.snapshot(entry)
            expiry = settings.choose_expiry(entry, quotes.expiration.unique())
            row.update({"Expiry": expiry, "Days": (expiry - entry).days})
            if expiry > pd.Timestamp.now(tz="UTC"):
                raise ValueError("Awaiting expiry.")
            chain = OptionChain(entry, expiry, quotes[quotes.expiration == expiry])
            result, reason = construct_portfolio(chain, market, ticker, settings)
            row["Expected"] = result.expected_profit
            row["Entry cost"] = result.costs.net
            row["Entry fees"] = result.costs.fees
            row["Budget used"] = result.costs.budget_used
            row["Spot quantity"] = result.spot
            for label, positions in [("Calls", result.calls), ("Puts", result.puts)]:
                row[label] = ", ".join(f"{strike:g} × {q:+g}" for strike, q in zip(chain.strikes, positions) if q)
            if not result.quantities.any():
                row.update({"Status": "No trade", "Reason": reason, "Realised": 0., "Delivery fee": 0., "Net": 0.})
                continue

            price = archive.delivery_price(expiry)
            source = "Deribit"
            if price is None:
                close = market.close_at(ticker, expiry)
                if not close or close[0] != expiry:
                    raise ValueError("No settlement price or exact expiry close.")
                price, source = close[1], "Binance proxy"
            outcome = settle(chain.strikes, result, price, daily=expiry.weekday() != 4)
            row.update({"Status": "Settled", "Source": source, "Settlement": price, "Realised": outcome.profit_before_delivery,
                        "Delivery fee": outcome.delivery_fee, "Net": outcome.profit})
        except (ValueError, OSError, RuntimeError) as error:
            row.update({"Status": "Skipped", "Reason": str(error)})
    return pd.DataFrame(rows)


def performance(results):
    completed = results[results.Status != "Skipped"].copy()
    if completed.empty:
        return completed
    completed = completed.sort_values("Expiry")
    completed["Cumulative"] = completed.Net.cumsum()
    peak = completed.Cumulative.cummax().clip(lower=0)
    completed["Drawdown"] = peak - completed.Cumulative
    return completed
