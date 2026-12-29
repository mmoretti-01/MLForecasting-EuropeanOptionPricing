"""Use matching predictions at the selected origin as inputs to a single terminal distribution."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from forecasting.storage import load_forecast
from portfolio.forecasts import LognormalForecast


@dataclass
class SavedInputs:
    spot: float
    years: float
    simple_return: float | None = None
    period_volatility: float | None = None


def saved_inputs(ticker=None, entry=None, expiry=None):
    """Only combine forecasts for the same instrument, origin and expiry."""
    st.sidebar.subheader("Saved forecasts")
    selected = None
    values = {}
    for task in ("return", "volatility"):
        run = load_forecast(task)
        if run is None or run.latest_forecast is None:
            st.sidebar.caption(f"Run {task.title()} in Forecasting to save predictions for this session.")
            continue
        forecast = run.latest_forecast
        key = (run.settings.ticker, forecast.timestamp, forecast.target_end)
        if ticker and key != (ticker, entry, expiry):
            st.sidebar.caption(f"Saved {task} · {key[0]} · {key[1]:%Y-%m-%d %H:%M} → {key[2]:%Y-%m-%d %H:%M} UTC. "
                               "Choose the same ticker, observation and expiry as the chain.")
            continue
        model = st.sidebar.selectbox(f"{task.title()} model", ["Manual", *forecast.predictions])
        if model == "Manual":
            continue
        if selected and selected != key:
            raise ValueError("Choose forecasts for the same ticker, origin and expiry, or set one input to Manual.")
        selected = key
        spot = forecast.spot_price
        values[task] = float(forecast.predictions[model])
        lower_bound = -1 if task == "return" else 0
        if not np.isfinite(values[task]) or values[task] <= lower_bound:
            raise ValueError(f"Invalid {task} for a lognormal distribution. Choose another model.")

    if selected is None:
        return None
    ticker, entry, expiry = selected
    st.sidebar.caption(f"{ticker} · {entry:%Y-%m-%d %H:%M} → {expiry:%Y-%m-%d %H:%M} UTC")
    years = (expiry - entry) / pd.Timedelta(days=365)
    return SavedInputs(spot, years, values.get("return"), values.get("volatility"))


def price_forecast(spot, years, market_vol, saved):
    st.sidebar.subheader("My lognormal forecast")
    if saved is None and market_vol is not None and st.sidebar.checkbox("Match market assumptions"):
        st.sidebar.caption("At matching forecasts, expected profit equals zero before costs. Any execution costs reduce it.")
        return LognormalForecast(spot, market_vol, years)

    if saved and saved.simple_return is not None:
        mean = spot * (1 + saved.simple_return)
        st.sidebar.metric("Expected price at expiration", f"{mean:,.2f}")
        st.sidebar.caption(f"Predicted return {saved.simple_return:+.3%} applied to entry spot.")
    else:
        default = spot if saved or market_vol is None else 95000.0
        mean = st.sidebar.number_input("Expected price at expiration", min_value=0.01, value=float(default))

    if saved and saved.period_volatility is not None:
        volatility = saved.period_volatility / np.sqrt(years)
        st.sidebar.metric("Annualised forecast volatility", f"{volatility:.2%}")
        st.sidebar.caption(f"Predicted period volatility {saved.period_volatility:.3%}.")
    else:
        volatility = st.sidebar.number_input("Forecast volatility (% annual)", min_value=0.1, max_value=300.0, value=45.0, step=1.0) / 100
    return LognormalForecast(mean, volatility, years)
