"""Choose an exact UTC origin and plan the earlier walk-forward windows."""

from datetime import timedelta

import pandas as pd
import streamlit as st

from data.option_data import OptionData
from data.stock_time import bars_per_session, forecast_end, schedule, sessions_before
from ml.settings import ValidationSettings, warmup_bars


def forecast_origin(ticker, archive, minutes, ui=st):
    start = pd.to_datetime(archive["start"], utc=True)
    end = pd.to_datetime(archive["end"], utc=True)
    bar = pd.Timedelta(minutes=minutes)
    stocks = archive.get("stocks", False)
    bars_per_day = bars_per_session(minutes) if stocks else 1440 // minutes
    can_use_options = ticker in ("BTCUSDT", "ETHUSDT")
    sources = ("Custom date and time", "Option-chain snapshot") if can_use_options else ("Custom date and time",)
    source = (
        ui.radio("Forecast origin", sources, horizontal=True, key="forecast_origin_source", persist_state="page")
        if len(sources) > 1
        else sources[0]
    )
    expiry = None

    if source == "Custom date and time":
        date_column, time_column = ui.columns(2)
        day = date_column.date_input(
            "Date (UTC)",
            end.date(),
            min_value=start.date(),
            max_value=end.date(),
            format="DD.MM.YYYY",
            key=f"forecast_date_{stocks}",
            persist_state="page",
        )
        time = time_column.time_input(
            "Time (UTC)", end.time(), step=60, key=f"forecast_time_{stocks}", persist_state="page"
        )
        origin = pd.Timestamp.combine(day, time).tz_localize("UTC")
    else:
        options = OptionData(ticker[:-4])
        dates = options.timestamps
        if dates.empty:
            ui.info("Save option snapshots in Archive first.")
            st.stop()
        origin = ui.selectbox(
            "Observation (UTC)",
            dates[::-1],
            format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"),
            key=f"snapshot_{ticker}",
            persist_state="page",
        )
        expiries = sorted(options.snapshot(origin).expiration.unique())
        if not expiries:
            ui.warning("No expiry passes the five-minute quote age limit.")
            st.stop()
        expiry = ui.selectbox(
            "Expiration (UTC)",
            expiries,
            format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"),
            key=f"expiry_{ticker}",
            persist_state="page",
        )

    if not start <= origin <= end:
        ui.warning(f"Extend the {ticker} archive to include {origin:%Y-%m-%d %H:%M} UTC and enough earlier training data.")
        st.stop()
    if expiry is not None:
        horizon, remainder = divmod(expiry - origin, bar)
        if remainder:
            ui.warning("Choose a candle interval that divides the option lifetime exactly.")
            st.stop()
    else:
        if stocks:
            session = schedule().loc[str(origin.date()) : str(origin.date())]
            if session.empty or not session.open.iloc[0] < origin <= session.close.iloc[0]:
                ui.warning("Choose a regular US trading session candle close.")
                st.stop()
            ui.caption(
                f"One regular trading day is {bars_per_day} bars. Early closes can move the endpoint into the next session."
            )
        unit = ui.radio(
            "Horizon unit",
            ("Bars", "Trading days" if stocks else "Days"),
            horizontal=True,
            key=f"unit_{stocks}",
            persist_state="page",
        )
        if unit != "Bars":
            horizon = (
                ui.number_input(
                    "Forecast horizon (days)", min_value=1, value=7, key=f"horizon_days_{stocks}", persist_state="page"
                )
                * bars_per_day
            )
        else:
            horizon = ui.number_input(
                "Prediction horizon (bars)",
                min_value=1,
                value=min(60, bars_per_day),
                key=f"horizon_bars_{stocks}",
                persist_state="page",
            )
        try:
            expiry = forecast_end(origin, horizon, minutes) if stocks else origin + horizon * bar
        except (ValueError, OverflowError) as error:
            ui.warning(str(error))
            st.stop()
    ui.caption(f"{origin:%Y-%m-%d %H:%M} → {expiry:%Y-%m-%d %H:%M} UTC · {horizon:,} bars")
    return origin, int(horizon)


def evaluation_controls(origin, archive, horizon, minutes, lookback, har_days, task, saved=None, ui=st):
    start = pd.to_datetime(archive["start"], utc=True)
    stocks = archive.get("stocks", False)
    bars = bars_per_session(minutes) if stocks else 1440 // minutes
    warmup = warmup_bars(task, lookback, horizon, har_days, bars)
    minimum = horizon // bars + 1
    if stocks:
        available = len(schedule().loc[str(start.date()) : str(origin.date())]) - 1 - warmup // bars
        ui.caption("Training and evaluation windows count US trading sessions.")
    else:
        available = (origin - start - timedelta(minutes=minutes * warmup)).days
    if saved:
        validation = saved
        training_label = f"{saved.training_days} training days" if saved.training_days else "All earlier history"
        ui.caption(
            f"{saved.mode.title()} · {training_label} · {saved.validation_folds} folds of "
            f"{saved.test_days} days · {saved.final_test_days} final test days"
        )
        try:
            saved.check_windows(minimum)
        except ValueError as error:
            ui.warning(str(error))
            return validation, False
    else:
        mode = ui.radio(
            "Training window", ("Expanding", "Rolling"), horizontal=True, key="training_mode", persist_state="page"
        )
        folds = ui.number_input(
            "Validation folds",
            min_value=1,
            max_value=10,
            value=2 if available >= 30 else 1,
            key=f"folds_{stocks}",
            persist_state="page",
        )
        default = max(minimum, min(14, available // 6))
        test = ui.number_input(
            "Days per validation fold", min_value=minimum, value=default, key=f"test_days_{stocks}", persist_state="page"
        )
        final = ui.number_input(
            "Final test period (days)", min_value=minimum, value=default, key=f"final_days_{stocks}", persist_state="page"
        )
        maximum = available - folds * test - final
        training = ui.number_input(
            "Initial training history (days)",
            min_value=minimum,
            value=max(minimum, min(180, maximum)),
            key=f"train_days_{stocks}",
            persist_state="page",
        )
        validation = ValidationSettings(test, folds, final, training, mode.lower())
    training = validation.training_days if validation.training_days is not None else minimum
    maximum = available - validation.evaluation_days
    if training > maximum:
        ui.warning(
            f"Need {training - maximum} more days of history. Shorten the windows, choose a later origin or extend the archive."
        )
        return validation, False
    if validation.training_days is None:
        return validation, True
    total = training + validation.evaluation_days
    first = sessions_before(origin, total) if stocks else origin - timedelta(days=total)
    ui.caption(f"First training window starts {first:%Y-%m-%d %H:%M} UTC. Only completed outcomes enter training.")
    return validation, True
