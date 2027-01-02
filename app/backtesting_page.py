"""Compare fixed-limit portfolios across saved option observations."""

import plotly.graph_objects as go
import streamlit as st

from data.market_data import MarketData
from data.option_data import OptionData, REPLAY_MINUTES
from data.providers.binance import DATA_FILE
from ml.config import ForecastConfig, load_configs
from ml.settings import ModelSettings, ValidationSettings
from portfolio.backtest import BacktestSettings, performance, run_backtest
from strategies.trading_controls import historical_entry_fee, spot_entry_fee, trading_controls


def show_window_illustration(ui, mode):
    mode = "rolling" if str(mode).lower() == "rolling" else "expanding"
    x0, cell, y0 = 28, 30, 42
    rows = []
    for row in range(2):
        train_start = (2 + row * 3) if mode == "rolling" else 0
        train_end = 9 + row * 3
        val_start, val_end = train_end + 1, train_end + 4
        for i in range(18):
            x, y = x0 + i * cell, y0 + row * 38
            fill, stroke = "#242424", "#687385"
            if train_start <= i <= train_end:
                fill, stroke = "#244b7c", "#4385ef"
            elif val_start <= i <= val_end:
                fill, stroke = "#1d5c47", "#25a478"
            rows.append(f'<rect x="{x}" y="{y}" width="25" height="25" rx="3" fill="{fill}" stroke="{stroke}"/>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 610 130" role="img" aria-label="{mode.title()} training windows and validation folds">
      <g font-family="Arial, sans-serif" font-size="13">
        <text x="28" y="20" fill="#8291a6">{mode.title()} window</text>
        <rect x="330" y="10" width="12" height="12" rx="2" fill="#244b7c" stroke="#4385ef"/>
        <text x="348" y="20" fill="#8291a6">Training</text>
        <rect x="438" y="10" width="12" height="12" rx="2" fill="#1d5c47" stroke="#25a478"/>
        <text x="456" y="20" fill="#8291a6">Validation</text>
        {"".join(rows)}
        <text x="28" y="122" fill="#8291a6">Earlier observations</text>
        <text x="565" y="122" text-anchor="end" fill="#8291a6">Later observations</text>
      </g>
    </svg>'''
    ui.image(svg, width="stretch")


def volatility_choice(configs, ticker, interval, maximum, ui=st):
    saved = {f"{c.name} · {c.selected_model}": c for c in configs if c.task == "volatility"}
    models = {"Persistence": "persistence", "HAR-RV": "har-rv", "GARCH": "garch", "EWMA": "ewma"}
    choice = ui.selectbox(
        "Volatility", [*reversed(saved), *models, "Market implied"], key=f"backtest_vol_{ticker}", persist_state="page"
    )
    if choice not in models:
        config = saved.get(choice)
        if config:
            show_window_illustration(ui, config.validation.mode)
        return config
    if choice in ("Persistence", "EWMA"):
        return models[choice]

    windows = {c.name: c for c in saved.values()}
    source = ui.selectbox(
        "Window preset", ["Custom windows", *reversed(windows)], key=f"backtest_preset_{ticker}", persist_state="page"
    )
    if source != "Custom windows":
        config = windows[source]
        validation = config.validation
        har = config.har_windows_days or (1, 7, 30)
        show_window_illustration(ui, validation.mode)
    else:
        days = ui.number_input("Initial training days", 1, value=180, key="backtest_history", persist_state="page")
        folds = ui.number_input("Validation folds", 1, 10, 2, key="backtest_folds", persist_state="page")
        mode = ui.selectbox("Training window", ["Expanding", "Rolling"], key="backtest_mode", persist_state="page")
        show_window_illustration(ui, mode)
        validation = ValidationSettings(maximum + 1, folds, maximum + 1, days, mode.lower())
        har = (1, 7, 30)
    har = har if choice == "HAR-RV" else ()
    return ForecastConfig(
        choice,
        ticker,
        "volatility",
        interval,
        1,
        ("simple_return",),
        har,
        validation,
        ModelSettings(names=()),
        models[choice],
    )


def archive_version(archive):
    files = [DATA_FILE, archive.delivery_file, *(archive.path(t) for t in archive.timestamps)]
    return tuple((f.name, f.stat().st_mtime_ns) for f in files if f.exists())


def show_results(results):
    completed = performance(results)
    skipped = results[results.Status == "Skipped"]
    visuals, trade_info = st.tabs(("Visuals", "Portfolios & trade info"))
    with visuals:
        if completed.empty:
            st.warning("No observations could be evaluated.")
        else:
            left, middle, right = st.columns(3)
            left.metric("Cumulative net P&L", f"${completed.Net.sum():,.2f}")
            middle.metric("Maximum drawdown", f"${completed.Drawdown.max():,.2f}")
            right.metric("Settled trades", f"{(completed.Status == 'Settled').sum()} / {len(results)}")
            if "Source" in completed and (completed.Source == "Binance proxy").any():
                st.info(
                    "Some outcomes use an expiry-price proxy. Update delivery prices in Archive → Options for official settlement."
                )

            curve = go.Figure()
            dates = [completed.Entry.min(), *completed.Expiry]
            curve.add_scatter(
                x=dates,
                y=[0.0, *completed.Cumulative],
                name="Net P&L",
                mode="lines+markers",
                line=dict(color="#0d9488", shape="hv"),
                hovertemplate="%{x|%d %b %Y} · $%{y:,.2f}<extra></extra>",
            )
            curve.add_hline(y=0, line_width=1, line_color="gray")
            curve.update_layout(title="Cumulative realised P&L after delivery fees", yaxis_title="USD", height=330)
            st.plotly_chart(curve, width="stretch")

            comparison = go.Figure()
            for name, color in [("Expected", "#a478ed"), ("Net", "#0d9488")]:
                comparison.add_bar(
                    x=completed.Entry.dt.strftime("%Y-%m-%d"),
                    y=completed[name],
                    name="Realised" if name == "Net" else name,
                    marker_color=color,
                )
            comparison.update_layout(
                title="Expected versus realised net P&L",
                yaxis_title="USD",
                xaxis=dict(type="category", title="Entry date (UTC)"),
                legend_orientation="h",
                height=380,
            )
            st.plotly_chart(comparison, width="stretch")

    with trade_info:
        if not completed.empty:
            st.subheader("Individual portfolios")
            table = completed[["Entry", "Expiry", "Status", "Expected", "Net"]].copy()
            table["Entry"] = table.Entry.dt.strftime("%d %b %Y %H:%M")
            table["Expiry"] = table.Expiry.dt.strftime("%d %b %Y %H:%M")
            table = table.rename(
                columns={"Entry": "Entry (UTC)", "Expiry": "Expiry (UTC)", "Expected": "Expected P&L", "Net": "Net P&L"}
            )
            st.dataframe(
                table,
                column_config={
                    "Expected P&L": st.column_config.NumberColumn(format="$%.2f"),
                    "Net P&L": st.column_config.NumberColumn(format="$%.2f"),
                },
                hide_index=True,
                width="stretch",
            )
            with st.expander("Execution details"):
                details = completed.reindex(
                    columns=[
                        "Entry",
                        "Expiry",
                        "Days",
                        "Solver",
                        "Realised",
                        "Delivery fee",
                        "Entry cost",
                        "Entry fees",
                        "Settlement",
                        "Source",
                        "Calls",
                        "Puts",
                        "Spot quantity",
                        "Budget used",
                    ]
                )
                details = details.rename(columns={"Realised": "Before delivery"})
                st.dataframe(
                    details,
                    column_config={"Spot quantity": st.column_config.NumberColumn(format="%.8f")},
                    hide_index=True,
                    width="stretch",
                )
            idle = completed[completed.Status == "No trade"]
            if not idle.empty:
                st.subheader("No-trade observations")
                st.dataframe(
                    idle[["Entry", "Expiry", "Reason"]],
                    column_config={"Reason": st.column_config.TextColumn(width="large")},
                    hide_index=True,
                    width="stretch",
                )
        if not skipped.empty:
            st.subheader("Skipped observations")
            st.dataframe(
                skipped.reindex(columns=["Entry", "Expiry", "Days", "Reason"]),
                column_config={"Reason": st.column_config.TextColumn(width="large")},
                hide_index=True,
                width="stretch",
            )
        if completed.empty and skipped.empty:
            st.info("No portfolio or skipped-trade details are available.")


def render_backtesting_page():
    view = st.session_state.get("backtest_view", "Configuration")
    st.header("Backtesting")
    if view == "Results":
        saved_signature, version, results = st.session_state.get("backtest", (None, None, None))
        if results is None:
            st.info("Run a backtest from Configuration to see results here.")
        elif saved_signature != st.session_state.get("backtest_current_signature") or version != archive_version(
            OptionData(saved_signature[0])
        ):
            st.info("Configuration or archive data changed. Run the backtest again to refresh these results.")
        else:
            show_results(results)
        return

    st.session_state.pop("backtest_current_signature", None)
    market_tab, expiry_tab, forecast_tab, execution_tab, limits_tab = st.tabs(
        ("Market", "Expiry", "Forecast", "Execution", "Limits")
    )
    with market_tab:
        coin = st.selectbox("Underlying", ["BTC", "ETH"], key="backtest_coin", persist_state="page")
        age = st.number_input("Maximum quote age (minutes)", 1, REPLAY_MINUTES, 5, key="backtest_age", persist_state="page")
    archive = OptionData(coin, age)
    dates = archive.timestamps
    ticker = coin + "USDT"
    if dates.empty or not DATA_FILE.exists():
        st.info(f"Save {coin} option snapshots and {ticker} candles under Archive first.")
        return
    market = MarketData(DATA_FILE)
    if ticker not in market.tickers:
        st.info(f"Add {ticker} to the crypto archive first.")
        return

    with expiry_tab:
        preferred = st.number_input(
            "Preferred expiry (days)", min_value=1, value=14, key="backtest_preferred", persist_state="page"
        )
        minimum = st.number_input("Minimum expiry (days)", min_value=1, value=11, key="backtest_min", persist_state="page")
        maximum = st.number_input("Maximum expiry (days)", min_value=1, value=18, key="backtest_max", persist_state="page")
        if maximum >= 28:
            st.warning("Portfolios may overlap. Each observation uses the full limits independently.")
    if not minimum <= preferred <= maximum:
        st.warning("Choose a preferred expiry inside the allowed range.")
        return

    try:
        configs = [c for c in load_configs() if c.ticker == ticker and c.interval == market.interval]
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Could not read forecast configurations. {error}")
        return
    prices = {f"{c.name} · {c.selected_model}": c for c in configs if c.task == "return"}
    with forecast_tab:
        returns = prices.get(
            st.selectbox(
                "Expected terminal price",
                ["Market forward", *prices],
                key=f"backtest_returns_{ticker}",
                persist_state="page",
            )
        )
        volatility = volatility_choice(configs, ticker, market.interval, maximum)
    with execution_tab:
        fee, rate = historical_entry_fee("backtest", default_usd=27.0 if coin == "BTC" else 0.0, ui=execution_tab)
        step = execution_tab.number_input(
            "Option quantity increment",
            min_value=0.0001,
            value=0.1 if coin == "BTC" else 1.0,
            format="%.4f",
            key=f"backtest_step_{coin}",
            persist_state="page",
        )
        spot_fee = spot_entry_fee("backtest", ui=execution_tab)
    with limits_tab:
        limits = trading_controls("backtest", historical=True, ui=limits_tab)

    settings = BacktestSettings(
        minimum, preferred, maximum, limits, fee, step, volatility, returns, fee_rate=rate, spot_fee_rate=spot_fee
    )
    signature = (coin, age, settings)
    st.session_state.backtest_current_signature = signature
    if st.button("Run backtest", type="primary", key="run_backtest"):
        progress = st.progress(0.0)
        version = archive_version(archive)
        results = run_backtest(archive, market, settings, lambda fraction, text: progress.progress(fraction, text=text))
        progress.empty()
        st.session_state.backtest = signature, version, results
        st.session_state.backtest_view = "Results"
        st.rerun()
