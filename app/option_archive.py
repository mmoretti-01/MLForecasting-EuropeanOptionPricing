"""Historical Deribit options in the Archive page."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from data.archive.fetch_options import missing_days, update_delivery_prices, update_options
from data.option_data import OptionData, REPLAY_MINUTES


def render_option_archive():
    st.subheader("Historical Deribit options")
    st.caption("Free Tardis replay covers the first day of each month. Snapshots use the latest ticker received before 08:00 UTC.")
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    left, middle, right = st.columns(3)
    coin = left.selectbox("Underlying", ("BTC", "ETH"))
    start = middle.date_input("From (UTC)", value=yesterday.replace(day=1), max_value=yesterday)
    end = right.date_input("Through (UTC)", value=yesterday, max_value=yesterday)
    minutes = st.selectbox("Replay length (minutes)", [1, 5, 10],
                           help="Applies to new downloads only. Longer replays can capture less frequently updated contracts.")
    age = st.number_input("Maximum quote age (minutes)", min_value=1, max_value=REPLAY_MINUTES, value=5,
                          help="Applied when reading saved snapshots. Changing this limit never downloads data.")
    archive = OptionData(coin, age)
    if start > end:
        st.warning("Choose a start date on or before the end date.")
        return
    if "option_update_message" in st.session_state:
        st.success(st.session_state.pop("option_update_message"))
    days = missing_days(archive, start, end)
    st.caption(f"{len(days)} missing first-of-month dates in this range. Progress follows replay time. Only the 08:00 snapshots are kept.")
    if st.button("Fetch missing option snapshots", type="primary", disabled=not days):
        progress = st.progress(0)
        try:
            count = update_options(archive, start, end, lambda fraction, message: progress.progress(fraction, text=message), minutes)
            st.session_state.option_update_message = f"Saved {count} {coin} snapshots."
            st.rerun()
        except Exception as error:
            st.error(f"Update stopped. Completed snapshots are saved. {error}")

    timestamps = archive.timestamps
    if timestamps.empty:
        st.info(f"No {coin} option snapshots saved yet.")
        return
    st.subheader("Deribit delivery prices")
    st.caption(f"Update {coin} settlement prices from the earliest saved snapshot through today.")
    if st.button("Update delivery prices"):
        try:
            count = update_delivery_prices(archive)
            st.success(f"{count} delivery prices on file.")
        except Exception as error:
            st.error(f"Could not update delivery prices. {error}")

    st.subheader(f"Saved {coin} snapshots")
    st.caption(f"{len(timestamps)} observation dates. Prices and spreads are in {coin}. Strikes are in USD.")
    left, right = st.columns(2)
    timestamp = left.selectbox("Observation (UTC)", timestamps[::-1], format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"))
    quotes = archive.snapshot(timestamp)
    if quotes.empty:
        st.warning("No contracts pass the current quote age limit on this date.")
    else:
        expiry = right.selectbox("Expiration (UTC)", quotes.expiration.unique(), format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"))
        delivery = archive.delivery_price(expiry)
        if delivery:
            st.caption(f"Deribit delivery price · ${delivery:,.2f}")
        chain = quotes[quotes.expiration == expiry]
        st.caption(f"{expiry - timestamp} to expiry · {len(chain)} contracts. A blank side means no price was quoted.")
        fields = ["strike_price", "type", "bid_amount", "bid_price", "midpoint", "ask_price", "ask_amount", "spread", "age_seconds"]
        st.dataframe(chain, column_order=fields + [c for c in chain if c not in fields], hide_index=True, width="stretch")

    with st.expander("Available forecast horizons", on_change="rerun") as panel:
        if panel.open:
            counts = archive.available_horizons()
            st.caption("Dates with at least one eligible contract at each exact horizon. This does not guarantee a tradable portfolio.")
            st.dataframe(pd.DataFrame({"Time to expiry": counts.index.astype(str), "Dates": counts.values}), hide_index=True, width="stretch")
