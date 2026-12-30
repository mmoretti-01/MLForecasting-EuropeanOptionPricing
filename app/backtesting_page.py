"""Compare fixed-limit portfolios across saved option observations."""

import plotly.graph_objects as go
import streamlit as st

from data.market_data import MarketData
from data.option_data import OptionData, REPLAY_MINUTES
from data.providers.binance import DATA_FILE
from ml.config import ForecastConfig, load_configs
from ml.settings import ModelSettings, ValidationSettings
from portfolio.backtest import BacktestSettings, performance, run_backtest
from portfolio.fem import TradingLimits
from strategies.trading_controls import historical_entry_fee, spot_entry_fee, trading_controls


def volatility_choice(configs, ticker, interval, maximum):
    saved = {f"{c.name} · {c.selected_model}": c for c in configs if c.task == "volatility"}
    models = {"Persistence": "persistence", "HAR-RV": "har-rv", "GARCH": "garch", "EWMA": "ewma"}
    choice = st.sidebar.selectbox("Volatility", [*reversed(saved), *models, "Market implied"])
    if choice not in models:
        return saved.get(choice)
    if choice == "Persistence":
        st.sidebar.caption("Use realised volatility over the previous period of the same length.")
        return "persistence"
    if choice == "EWMA":
        st.sidebar.caption("Weight past squared returns with 0.94 daily decay.")
        return "ewma"

    windows = {c.name: c for c in saved.values()}
    source = st.sidebar.selectbox("Training windows", [*reversed(windows), "Custom windows"])
    if source in windows:
        config = windows[source]
        validation = config.validation
        har = config.har_windows_days or (1, 7, 30)
    else:
        days = st.sidebar.number_input("Initial training days", 1, value=180)
        folds = st.sidebar.number_input("Validation folds", 1, 10, 2)
        mode = st.sidebar.radio("Training window", ["Expanding", "Rolling"])
        validation = ValidationSettings(maximum + 1, folds, maximum + 1, days, mode.lower())
        har = (1, 7, 30)
    har = har if choice == "HAR-RV" else ()
    st.sidebar.caption(f"{validation.training_days} days · {validation.mode} · {validation.validation_folds} validation folds")
    if har:
        st.sidebar.caption("HAR-RV windows (days) · " + ", ".join(map(str, har)))
    return ForecastConfig(choice, ticker, "volatility", interval, 1, ("simple_return",), har,
                          validation, ModelSettings(names=()), models[choice])


def show_results(results):
    completed = performance(results)
    skipped = results[results.Status == "Skipped"]
    if not completed.empty:
        left, middle, right = st.columns(3)
        left.metric("Cumulative net P&L", f"{completed.Net.sum():,.2f} USD")
        middle.metric("Maximum drawdown", f"${completed.Drawdown.max():,.2f}")
        right.metric("Settled trades", f"{(completed.Status == 'Settled').sum()} / {len(results)}")
        idle = (completed.Status == "No trade").sum()
        st.caption(f"{len(completed)} evaluated · {idle} chose no positions · {len(skipped)} skipped. Drawdown uses settled P&L only.")
        if idle:
            st.caption("No trade means the optimiser chose no positions under your quotes, fees and limits. These dates count as zero P&L.")
        if "Source" in completed and (completed.Source == "Binance proxy").any():
            st.info("Some outcomes use the Binance close at expiry as a USD proxy. Update delivery prices in Archive → Options for official settlement.")

        curve = go.Figure()
        dates = [completed.Entry.min(), *completed.Expiry]
        curve.add_scatter(x=dates, y=[0., *completed.Cumulative], name="Net P&L", mode="lines+markers",
                          line=dict(color="#0d9488", shape="hv"), hovertemplate="%{x|%d %b %Y} · $%{y:,.2f}<extra></extra>")
        curve.add_hline(y=0, line_width=1, line_color="gray")
        curve.update_layout(title="Cumulative realised P&L after delivery fees", yaxis_title="USD", height=330)
        st.plotly_chart(curve, width="stretch")

        comparison = go.Figure()
        for name, color in [("Expected", "#a478ed"), ("Net", "#0d9488")]:
            comparison.add_bar(x=completed.Entry.dt.strftime("%Y-%m-%d"), y=completed[name], name="Realised" if name == "Net" else name, marker_color=color)
        comparison.update_layout(title="Expected versus realised net P&L", yaxis_title="USD",
                                 xaxis=dict(type="category", title="Entry date (UTC)"), legend_orientation="h", height=380)
        st.plotly_chart(comparison, width="stretch")
        st.caption("Both bars include bid–ask execution, entry fees and estimated delivery fees.")
        st.subheader("Individual portfolios")
        columns = ["Entry", "Expiry", "Days", "Status", "Solver", "Expected", "Realised", "Delivery fee", "Net",
                   "Cumulative", "Drawdown", "Entry cost", "Entry fees", "Settlement", "Source", "Calls", "Puts", "Spot quantity", "Budget used"]
        table = completed.reindex(columns=columns).rename(columns={"Realised": "Before delivery"})
        precision = {name: 2 for name in table.select_dtypes("float") if name != "Spot quantity"}
        spot_column = st.column_config.NumberColumn(format="%.8f")
        st.dataframe(table.round(precision), column_config={"Spot quantity": spot_column}, hide_index=True, width="stretch")
        if idle:
            st.subheader("Why no trade?")
            st.caption("These checks relax the quantity increment first, then remove entry fees too. They keep the observed bid and ask and the same risk limits.")
            st.dataframe(completed.loc[completed.Status == "No trade", ["Entry", "Expiry", "Reason"]], hide_index=True, width="stretch")
    else:
        st.warning("No observations could be evaluated.")
    if not skipped.empty:
        st.subheader("Skipped observations")
        st.dataframe(skipped.reindex(columns=["Entry", "Expiry", "Days", "Reason"]), hide_index=True, width="stretch")


def render_backtesting_page():
    st.header("Strategy backtesting")
    st.caption("One portfolio per archived observation. Hold to expiry with fixed limits and no reinvestment.")
    coin = st.sidebar.selectbox("Underlying", ["BTC", "ETH"])
    age = st.sidebar.number_input("Maximum quote age (minutes)", 1, REPLAY_MINUTES, 5)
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
    st.sidebar.subheader("Expiry in days")
    preferred = st.sidebar.number_input("Preferred", min_value=1, value=14)
    minimum = st.sidebar.number_input("Minimum", min_value=1, value=11)
    maximum = st.sidebar.number_input("Maximum", min_value=1, value=18)
    if not minimum <= preferred <= maximum:
        st.warning("Choose a preferred expiry inside the allowed range.")
        return
    st.sidebar.caption("Use the closest expiry in range. Ties go to the earlier date.")
    if maximum >= 28:
        st.warning("Portfolios may overlap. Each observation uses the full limits independently.")
    st.sidebar.subheader("Forecast")
    try:
        configs = [c for c in load_configs() if c.ticker == ticker and c.interval == market.interval]
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Could not read forecast configurations. {error}")
        return
    prices = {f"{c.name} · {c.selected_model}": c for c in configs if c.task == "return"}
    returns = prices.get(st.sidebar.selectbox("Expected terminal price", ["Market forward", *prices]))
    volatility = volatility_choice(configs, ticker, market.interval, maximum)
    st.sidebar.caption(f"{ticker} · {market.interval} bars. Only the selected models refit at entry. Run validation in Forecasting.")
    st.sidebar.subheader("Execution")
    fee, rate = historical_entry_fee("backtest", default_usd=27. if coin == "BTC" else 0.)
    step = st.sidebar.number_input("Option quantity increment", min_value=0.0001, value=0.1 if coin == "BTC" else 1., format="%.4f")
    st.caption(f"{len(dates)} {coin} snapshots · {dates.min():%d %b %Y} to {dates.max():%d %b %Y} · {minimum}–{maximum} days to expiry")
    with st.expander("Fixed trading limits", expanded=True):
        if "backtest_limits" not in st.session_state:
            st.session_state.backtest_limits = TradingLimits(2., 1000., 1000.)
        limits = trading_controls("backtest", historical=True)
        st.caption("Loss and risk limits include estimated delivery fees. Gross purchases include buy-side entry fees.")
    settings = BacktestSettings(minimum, preferred, maximum, limits, fee, step, volatility, returns, fee_rate=rate, spot_fee_rate=spot_entry_fee("backtest"))
    files = [DATA_FILE, archive.delivery_file, *(archive.path(t) for t in dates)]
    signature = (coin, age, settings, tuple((f.name, f.stat().st_mtime_ns) for f in files if f.exists()))
    if st.button("Run backtest", type="primary"):
        progress = st.progress(0.)
        results = run_backtest(archive, market, settings, lambda fraction, text: progress.progress(fraction, text=text))
        progress.empty()
        st.session_state.backtest = signature, results
    previous, results = st.session_state.get("backtest", (None, None))
    if signature == previous:
        show_results(results)
    elif previous:
        st.info("Settings or archive changed. Run the backtest again to refresh results.")
