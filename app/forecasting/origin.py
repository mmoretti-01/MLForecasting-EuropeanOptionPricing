"""Choose an exact UTC origin and plan the earlier walk-forward windows."""

from datetime import timedelta

import pandas as pd
import streamlit as st

from data.option_data import OptionData
from data.stock_time import bars_per_session, forecast_end, schedule, sessions_before
from ml.settings import ValidationSettings, warmup_bars


def forecast_origin(ticker, archive, minutes):
    start = pd.Timestamp(archive["start"])
    end = pd.Timestamp(archive["end"])
    choices = ["Latest available", "Custom date and time"]
    if ticker in ("BTCUSDT", "ETHUSDT"):
        choices.append("Option snapshot")
    source = st.selectbox("Forecast origin", choices)
    bar = pd.Timedelta(minutes=minutes)
    stocks = archive.get("stocks", False)
    bars_per_day = bars_per_session(minutes) if stocks else 1440 // minutes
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
        if stocks:
            session = schedule().loc[str(origin.date()):str(origin.date())]
            if session.empty or not session.open.iloc[0] < origin <= session.close.iloc[0]:
                st.warning("Choose a regular US trading session candle close.")
                st.stop()
            st.caption(f"One regular trading day is {bars_per_day} bars. Early closes can move the endpoint into the next session.")
        unit = st.radio("Horizon unit", ("Bars", "Trading days" if stocks else "Days"), horizontal=True)
        if unit != "Bars":
            horizon = st.number_input("Forecast horizon (days)", min_value=1, value=7) * bars_per_day
        else:
            horizon = st.number_input("Prediction horizon (bars)", min_value=1, value=min(60, bars_per_day))
        try:
            expiry = forecast_end(origin, horizon, minutes) if stocks else origin + horizon * bar
        except ValueError as error:
            st.warning(str(error))
            st.stop()
    st.caption(f"{origin:%Y-%m-%d %H:%M} → {expiry:%Y-%m-%d %H:%M} UTC · {horizon:,} bars")
    return origin, int(horizon)


def evaluation_controls(origin, archive, horizon, minutes, lookback, har_days, task, saved=None):
    start = pd.Timestamp(archive["start"])
    stocks = archive.get("stocks", False)
    bars = bars_per_session(minutes) if stocks else 1440 // minutes
    warmup = warmup_bars(task, lookback, horizon, har_days, bars)
    minimum = horizon // bars + 1
    if stocks:
        available = len(schedule().loc[str(start.date()):str(origin.date())]) - 1 - warmup // bars
        st.caption("Training and evaluation windows count US trading sessions.")
    else:
        available = (origin - start - timedelta(minutes=minutes * warmup)).days
    if saved:
        validation = saved
        st.caption(f"{saved.mode.title()} · {saved.training_days} training days · {saved.validation_folds} folds of "
                   f"{saved.test_days} days · {saved.final_test_days} final test days")
        try:
            saved.check_windows(minimum)
        except ValueError as error:
            st.warning(str(error))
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
    maximum = available - validation.evaluation_days
    if training > maximum:
        st.warning(f"Need {training - maximum} more days of history. Shorten the windows, choose a later origin or extend the archive.")
        return validation, False
    total = training + validation.evaluation_days
    first = sessions_before(origin, total) if stocks else origin - timedelta(days=total)
    st.caption(f"First training window starts {first:%Y-%m-%d %H:%M} UTC. Only completed outcomes enter training.")
    return validation, True
