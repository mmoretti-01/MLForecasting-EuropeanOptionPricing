"""Use matching holdout predictions as inputs to a single terminal distribution."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from data.time_utils import interval_to_minutes
from forecasting.storage import load_forecast
from portfolio.forecasts import LognormalForecast


@dataclass
class SavedInputs:
    spot: float
    years: float
    simple_return: float | None = None
    period_volatility: float | None = None


def saved_inputs(ticker=None, entry=None, expiry=None):
    """Match the selected chain or use the latest common simulated forecast origin."""
    st.sidebar.subheader("Saved forecasts")
    selected = {}
    for task in ("return", "volatility"):
        run = load_forecast(task)
        if run is None or not run.final_test.predictions:
            st.sidebar.caption(f"Run {task.title()} in Forecasting to save predictions for this session.")
            continue
        duration = pd.Timedelta(minutes=run.settings.horizon * interval_to_minutes(run.interval))
        times = run.final_test.timestamps
        if ticker is not None and (ticker != run.settings.ticker or expiry - entry != duration or entry not in times):
            st.sidebar.caption(f"Saved {task} · {run.settings.ticker} · {duration} · {times[0]:%Y-%m-%d %H:%M} to {times[-1]:%Y-%m-%d %H:%M} UTC. "
                               "Needs the same ticker, observation time and expiry as the chain.")
            continue
        model = st.sidebar.selectbox(f"{task.title()} model", ["Manual", *run.final_test.predictions])
        if model != "Manual":
            selected[task] = (run, model, duration, times)

    if not selected:
        return None

    first, *others = selected.values()
    run, _, duration, times = first
    for other, _, horizon, origins in others:
        if run.settings.ticker != other.settings.ticker or duration != horizon:
            raise ValueError("Choose forecasts for the same ticker and horizon, or set one input to Manual.")
        if entry is None and times[-1] != origins[-1]:
            times = sorted(set(times).intersection(origins))
    if not times:
        raise ValueError("The saved forecasts have no common observation. Set one input to Manual.")
    if entry is None:
        entry = times[-1]
        expiry = entry + duration

    values = {}
    for task, (result, model, _, origins) in selected.items():
        i = -1 if origins[-1] == entry else origins.index(entry)
        if result is run:
            spot = result.final_test.spot_prices[i]
        values[task] = float(result.final_test.predictions[model][i])
        lower_bound = -1 if task == "return" else 0
        if not np.isfinite(values[task]) or values[task] <= lower_bound:
            raise ValueError(f"The saved {task} cannot define a lognormal distribution. Choose another model.")
    st.sidebar.caption(f"{run.settings.ticker} · {entry:%Y-%m-%d %H:%M} → {expiry:%Y-%m-%d %H:%M} UTC · final holdout")
    return SavedInputs(spot, duration / pd.Timedelta(days=365), values.get("return"), values.get("volatility"))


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
