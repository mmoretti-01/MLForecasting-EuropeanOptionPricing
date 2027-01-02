"""Streamlit navigation for the Quant app."""

from pathlib import Path
import sys

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(1, str(PROJECT_DIR))

TITLE = "Degenerate gambling"
st.set_page_config(page_title=TITLE, page_icon="📈", layout="wide")


def select_view(key, value):
    st.session_state[key] = value
    if key == "fem_market_source":
        st.session_state.strategy_view = "Market & forecast"


def sidebar_choices(key, choices, *, horizontal=False):
    selected = st.session_state.setdefault(key, choices[0][0])
    columns = st.sidebar.columns(len(choices), gap="small") if horizontal else [st.sidebar] * len(choices)
    for column, (label, icon) in zip(columns, choices):
        column.button(
            label,
            icon=f":material/{icon}:",
            width="stretch",
            type="primary" if selected == label else "secondary",
            key=f"{key}_{label}",
            on_click=select_view,
            args=(key, label),
        )
    return selected


def strategy_navigation():
    from data.option_data import OptionData

    mode = sidebar_choices(
        "strategy_mode", (("FEM Optimiser", "psychology"), ("Portfolio editor", "edit_note")), horizontal=True
    )
    if mode == "Portfolio editor":
        sidebar_choices("strategy_editor_view", CONFIG_VIEWS)
        return
    if "fem_market_source" not in st.session_state:
        available = any(not OptionData(coin).timestamps.empty for coin in ("BTC", "ETH"))
        st.session_state.fem_market_source = "Historical market" if available else "Simulated market"
    sidebar_choices(
        "fem_market_source", (("Historical market", "history"), ("Simulated market", "science")), horizontal=True
    )
    sidebar_choices(
        "strategy_view", (("Market & forecast", "monitoring"), ("Constraints", "tune"), ("Results", "insights"))
    )


CONFIG_VIEWS = (("Configuration", "tune"), ("Results", "insights"))


def market_page(render):
    from common import read_archive_info
    from data.providers.binance import DATA_FILE as CRYPTO_DATA_FILE
    from data.providers.yahoo import DATA_FILE as STOCK_DATA_FILE

    market = st.sidebar.selectbox("Market", ("Crypto", "Stocks"))
    data_file = STOCK_DATA_FILE if market == "Stocks" else CRYPTO_DATA_FILE
    if not data_file.exists():
        st.error(f"No saved {market.lower()} data. Open the Archive page and update it first.")
        return
    archive_info = read_archive_info(data_file, infer_interval=True)
    if archive_info["inferred"]:
        st.caption(f"Plot interval inferred from the most common timestamp spacing ({archive_info['interval']}).")
    if not archive_info["interval"]:
        st.error("This archive needs an interval label. Open the Archive page and rebuild it.")
        return
    if not archive_info["tickers"]:
        st.error("The archive contains no tickers. Open the Archive page and update it.")
        return

    render(data_file, archive_info)


def main():
    # Load only the active workspace. Home needs neither the solver nor the ML stack.
    from home_page import render_home, select_page

    mode = st.session_state.get("active_page", "Home")
    if mode == "Home":
        return render_home(TITLE)

    st.sidebar.title(TITLE)
    st.sidebar.button("Home", width="stretch", on_click=select_page, args=("Home",))
    st.sidebar.divider()
    if mode == "Strategy":
        from strategies.strategies_page import render_strategies_page

        strategy_navigation()
        render_strategies_page()
    elif mode == "Backtesting":
        from backtesting_page import render_backtesting_page

        sidebar_choices("backtest_view", CONFIG_VIEWS)
        render_backtesting_page()
    elif mode == "Forecasting":
        from forecasting.forecasting_page import render_forecasting_page

        sidebar_choices("forecast_view", CONFIG_VIEWS)
        render_forecasting_page()
    elif mode == "Option pricing":
        from options_page import render_options_page

        render_options_page()
    elif mode == "Archive":
        from archive_page import render_archive_page

        render_archive_page()
    elif mode == "Correlations":
        from correlation_page import render_correlation_page

        market_page(render_correlation_page)
    elif mode == "Plot":
        from plot_page import render_plot_page

        market_page(render_plot_page)


main()
