"""Choose an exact UTC origin and plan the earlier walk-forward windows."""

from datetime import timedelta

import pandas as pd
import streamlit as st

from data.option_data import OptionData
from ml.settings import ValidationSettings


def forecast_origin(ticker, archive, minutes):
    start = pd.Timestamp(archive["start"])
    end = pd.Timestamp(archive["end"])
    choices = ["Latest available", "Custom date and time"]
    if ticker in ("BTCUSDT", "ETHUSDT"):
        choices.append("Option snapshot")
    source = st.selectbox("Forecast origin", choices)
    bar = pd.Timedelta(minutes=minutes)
    bars_per_day = 1440 // minutes
    origin, expiry = end, None

    if source == "Custom date and time":
        day = st.date_input("Forecast date (UTC)", end.date(), min_value=start.date(), max_value=end.date())
        time = st.time_input("Candle close (UTC)", end.time(), step=60)
        origin = pd.Timestamp.combine(day, time).tz_localize("UTC")
    if source == "Option snapshot":
        options = OptionData(ticker[:-4])
        dates = options.timestamps
        if dates.empty:
            st.info("Save option snapshots in Archive first.")
            st.stop()
        origin = st.selectbox("Observation (UTC)", dates[::-1], format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"))
        expiries = sorted(options.snapshot(origin).expiration.unique())
        if not expiries:
            st.warning("No expiry passes the five-minute quote age limit.")
            st.stop()
        expiry = st.selectbox("Expiration (UTC)", expiries, format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"))

    if not start <= origin <= end:
        st.warning(f"Extend the {ticker} archive to include {origin:%Y-%m-%d %H:%M} UTC and enough earlier training data.")
        st.stop()
    if expiry is not None:
        horizon, remainder = divmod(expiry - origin, bar)
        if remainder:
            st.warning("Choose a candle interval that divides the option lifetime exactly.")
            st.stop()
    else:
        unit = st.radio("Horizon unit", ("Bars", "Days"), horizontal=True)
        if unit == "Days":
            horizon = st.number_input("Forecast horizon (days)", min_value=1, value=7) * bars_per_day
        else:
            horizon = st.number_input("Prediction horizon (bars)", min_value=1, value=min(60, bars_per_day))
        expiry = origin + horizon * bar
    st.caption(f"{origin:%Y-%m-%d %H:%M} → {expiry:%Y-%m-%d %H:%M} UTC · {horizon:,} bars")
    return origin, int(horizon)


def evaluation_controls(origin, archive, horizon, minutes, lookback, har_days, task, saved=None):
    start = pd.Timestamp(archive["start"])
    duration = timedelta(minutes=minutes * horizon)
    warmup = max(timedelta(minutes=minutes * lookback), timedelta(days=max(har_days, default=0)))
    if task == "volatility":
        warmup = max(warmup, duration)
    available = (origin - start - warmup).days
    minimum = duration.days + 1
    if saved:
        validation = saved
        st.caption(f"{saved.mode.title()} · {saved.training_days} training days · {saved.validation_folds} folds of "
                   f"{saved.test_days} days · {saved.final_test_days} final test days")
        if min(saved.training_days, saved.test_days, saved.final_test_days) < minimum:
            st.warning(f"This horizon needs at least {minimum} days per window. Choose a shorter horizon or another configuration.")
            return validation, False
    else:
        mode = st.radio("Training window", ("Expanding", "Rolling"), horizontal=True)
        folds = st.number_input("Validation folds", min_value=1, max_value=10, value=2 if available >= 30 else 1)
        default = max(minimum, min(14, available // 6))
        test = st.number_input("Days per validation fold", min_value=minimum, value=default)
        final = st.number_input("Final test period (days)", min_value=minimum, value=default)
        maximum = available - folds * test - final
        training = st.number_input("Initial training history (days)", min_value=minimum, value=max(minimum, min(180, maximum)))
        validation = ValidationSettings(test, folds, final, training, mode.lower())
    training = validation.training_days
    first = origin - timedelta(days=validation.evaluation_days)
    maximum = available - validation.evaluation_days
    st.caption(f"First training window starts {first - timedelta(days=training):%Y-%m-%d %H:%M} UTC. "
               "Fit once per fold and refit at the forecast origin. Only completed outcomes enter training.")
    if training > maximum:
        st.warning(f"Need {training - maximum} more days of history. Shorten the windows, choose a later origin or extend the archive.")
    return validation, training <= maximum
