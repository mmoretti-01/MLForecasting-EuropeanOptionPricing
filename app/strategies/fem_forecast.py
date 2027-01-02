"""Choose the two inputs to the terminal distribution independently."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from forecasting.storage import load_forecast
from portfolio.forecasts import physical_forecast
from .fem_configs import configured_predictions


@dataclass
class ForecastChoice:
    price_source: str
    vol_source: str
    spot: float | None = None
    years: float | None = None
    simple_return: float | None = None
    period_volatility: float | None = None


def forecast_sources(ticker=None, entry=None, expiry=None, forward_available=True, iv_available=True, ui=st):
    prices = (["Market forward"] if forward_available else []) + ["Manual", "Saved forecast"]
    vols = ["Manual", "Saved forecast"] + (["Market implied"] if iv_available else [])
    if ticker:
        prices.append("Forecast configuration")
        vols.append("Forecast configuration")
    price_source = ui.selectbox("Expected terminal price", prices, key=f"fem_price_{ticker}", persist_state="page")
    vol_source = ui.selectbox("Volatility source", vols, key=f"fem_vol_{ticker}", persist_state="page")
    choice = ForecastChoice(price_source, vol_source)
    selected = (ticker, entry, expiry) if ticker else None

    sources = {"return": price_source, "volatility": vol_source}
    tasks = [task for task, source in sources.items() if source == "Forecast configuration"]
    values = configured_predictions(tasks, ticker, entry, expiry, ui=ui)
    for task, source in sources.items():
        if source != "Saved forecast":
            continue
        run = load_forecast(task)
        if run is None or run.latest_forecast is None:
            raise ValueError(f"Run {task.title()} in Forecasting first or choose another {task} source.")
        forecast = run.latest_forecast
        key = (run.settings.ticker, forecast.timestamp, forecast.target_end)
        if selected and selected != key:
            raise ValueError(
                f"Saved {task} covers {key[0]} from {key[1]:%Y-%m-%d %H:%M} to {key[2]:%Y-%m-%d %H:%M} UTC. "
                "Match the ticker, observation and expiry or change the forecast source."
            )
        selected = key
        model = ui.selectbox(
            f"{task.title()} model", list(forecast.predictions), key=f"fem_model_{task}", persist_state="page"
        )
        values[task] = float(forecast.predictions[model])
        choice.spot = forecast.spot_price
        choice.years = (forecast.target_end - forecast.timestamp) / pd.Timedelta(days=365)

    for task, value in values.items():
        if not np.isfinite(value) or value <= (-1 if task == "return" else 0):
            raise ValueError(f"Invalid {task} for a lognormal distribution. Choose another model.")
        if task == "return":
            choice.simple_return = value
        else:
            choice.period_volatility = value

    if choice.spot is not None and not ticker:
        ticker, entry, expiry = selected
        ui.caption(
            f"{ticker} · observation {entry:%Y-%m-%d %H:%M} UTC · {expiry_duration((expiry - entry) / pd.Timedelta(days=1))} to expiry"
        )
    return choice


def price_forecast(choice, spot, years, forward, market_vol, ui=st):
    if choice.price_source == "Manual":
        mean = ui.number_input(
            "Expected price at expiration",
            min_value=0.01,
            value=float(forward or spot),
            key=f"fem_mean_{forward or spot}",
            persist_state="page",
        )
    else:
        mean = forward

    if choice.vol_source == "Manual":
        volatility = (
            ui.number_input(
                "Forecast volatility (% annual)",
                min_value=0.1,
                max_value=300.0,
                value=45.0,
                step=1.0,
                key="fem_manual_vol",
                persist_state="page",
            )
            / 100
        )
    else:
        volatility = market_vol
    return physical_forecast(spot, years, mean, volatility, choice.simple_return, choice.period_volatility)


def expiry_duration(days):
    value, unit = (days, "day") if days >= 1 else (days * 24, "hour")
    return f"{value:g} {unit}" + ("" if np.isclose(value, 1) else "s")


def show_overview(spot, forward, market_vol, forecast):
    price, reference, iv, term = st.columns(4)
    price.metric("Spot price", f"${spot:,.2f}")
    reference.metric("Market forward", f"${forward:,.2f}" if forward else "—")
    iv.metric("ATM implied volatility", f"{market_vol:.2%}" if market_vol else "—")
    term.metric("Time to expiry", expiry_duration(forecast.years * 365))

    price_gap = f"{forecast.mean / forward - 1:+.2%}" if forward else "—"
    vol_gap = f"{100 * (forecast.volatility - market_vol):+.2f} pp" if market_vol else "—"
    rows = {
        "At expiry": ["Expected price", "Annual volatility"],
        "Market": [f"${forward:,.2f}" if forward else "—", f"{market_vol:.2%}" if market_vol else "—"],
        "My forecast": [f"${forecast.mean:,.2f}", f"{forecast.volatility:.2%}"],
        "Difference": [price_gap, vol_gap],
    }
    st.dataframe(rows, hide_index=True, width="stretch")
