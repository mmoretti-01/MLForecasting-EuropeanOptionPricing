"""Same-time and lagged correlations between selected ML inputs."""

from datetime import date, timedelta
from io import BytesIO

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import streamlit as st

from analysis.feature_correlations import correlation_matrix, matched_correlation, window_correlations
from data.time_utils import interval_to_minutes
from common import ML_FEATURES, slider_with_number
from correlation_diagram import correlation_diagram
from ml.prepare_data import feature_history
from plots.functions.features import feature_label


def draw_map(matrix, features, lag=0, spread=None):
    labels = [feature_label(name) for name in features]
    size = len(labels)
    width = 3 + size * (0.95 if spread is not None else 0.69)
    fig, ax = plt.subplots(figsize=(max(7, width), max(6, width - 1)), layout="constrained")
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    cmap = LinearSegmentedColormap.from_list(
        "correlation",
        [
            (0, (0.13, 0.40, 0.78, 0.9)),
            (0.5, (0.5, 0.56, 0.64, 0.08)),
            (1, (0.83, 0.23, 0.20, 0.9)),
        ],
    )
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap=cmap, interpolation="nearest")
    ax.set_xticks(range(size), labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(size), labels)
    offset = f" + {lag} {'bar' if lag == 1 else 'bars'}" if lag else ""
    ax.set_xlabel(f"Columns · time t{offset}", labelpad=12)
    ax.set_ylabel("Rows · time t", labelpad=12)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_facecolor("none")
    text_color = chart_text_color()
    if spread is None:
        for (row, col), value in np.ndenumerate(matrix):
            text = f"{value:z.3f}" if np.isfinite(value) else "—"
            color = "white" if abs(value) >= 0.6 else text_color
            ax.text(col, row, text, ha="center", va="center", color=color, fontsize=9)
    else:
        draw_triangles(ax, matrix, spread, text_color)
    fig.colorbar(
        image,
        ax=ax,
        shrink=0.78,
        ticks=[-1, -0.5, 0, 0.5, 1],
        label="Mean correlation" if spread is not None else "Correlation",
    )
    style_chart(fig)
    return fig


def chart_text_color():
    theme = getattr(getattr(st, "context", None), "theme", None)
    return "#e6edf5" if getattr(theme, "type", None) == "dark" else "#26364a"


def style_chart(fig):
    color = chart_text_color()
    for ax in fig.axes:
        ax.patch.set_alpha(0)
        ax.tick_params(colors=color)
        ax.xaxis.label.set_color(color)
        ax.yaxis.label.set_color(color)
        for spine in ax.spines.values():
            spine.set_edgecolor("#8291a6")


def draw_triangles(ax, means, spread, text_color):
    # The upper left retains the mean colour. Overlay the lower right with the spread.
    limit = max(0.1, np.nan_to_num(spread).max())
    spread_cmap = LinearSegmentedColormap.from_list(
        "spread",
        [
            (0.35, 0.24, 0.65, 0.10),
            (0.35, 0.24, 0.65, 0.90),
        ],
    )
    scale = plt.cm.ScalarMappable(plt.Normalize(0, limit), cmap=spread_cmap)
    for (row, col), mean in np.ndenumerate(means):
        std = spread[row, col]
        if not np.isfinite(std):
            ax.text(col, row, "—", ha="center", va="center", color=text_color)
            continue
        x = [col + 0.5, col + 0.5, col - 0.5]
        y = [row - 0.5, row + 0.5, row + 0.5]
        ax.fill(x, y, facecolor=scale.to_rgba(std), edgecolor="#8291a6", linewidth=0.6)
        ax.text(
            col - 0.18,
            row - 0.25,
            f"{mean:z.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(mean) > 0.6 else text_color,
        )
        ax.text(
            col + 0.18,
            row + 0.25,
            f"{std:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if scale.norm(std) > 0.6 else text_color,
        )
    ax.figure.colorbar(scale, ax=ax, shrink=0.78, label="Standard deviation")


def select_analysis(analysis):
    st.session_state["correlation_analysis"] = analysis


def analysis_buttons():
    choices = (("Same time", "sync"), ("Time difference", "schedule"), ("Time dependent", "timeline"))
    selected = st.session_state.get("correlation_analysis")
    for column, (label, icon) in zip(st.columns(3), choices):
        column.button(
            label,
            icon=f":material/{icon}:",
            width="stretch",
            type="primary" if selected == label else "secondary",
            on_click=select_analysis,
            args=(label,),
            key=f"analysis_{icon}",
        )
    return selected


def render_correlation_page(data_file, archive):
    st.header("Correlations")
    options = tuple(
        dict.fromkeys(("simple_return", "rolling_volatility", "volume", *ML_FEATURES, *archive["candle_features"]))
    )
    defaults = ("simple_return", "rolling_volatility", "volume")
    with st.sidebar.expander("Correlation settings", expanded=True):
        ticker = st.selectbox("Ticker", archive["tickers"])
        method = st.radio(
            "Correlation",
            ("Pearson", "Spearman"),
            horizontal=True,
            help="Pearson compares values linearly. Spearman compares ranks.",
        )
        first = date.fromisoformat(archive["start"][:10])
        last = date.fromisoformat(archive["end"][:10])
        default_day = max(first, last - timedelta(days=90 if archive["interval"] == "1d" else 7))
        selected_day = st.date_input(
            "Date (UTC)",
            value=default_day,
            min_value=first,
            max_value=last,
            format="DD.MM.YYYY",
            help="Start date for time-dependent analysis.",
        )
        window = slider_with_number("Shared lookback (bars)", 2, 500, 30, "map_window")
        features = st.multiselect("Features", options, default=defaults, format_func=feature_label)

    analysis = analysis_buttons()
    if analysis is None:
        st.info("Choose an analysis type to display the correlation results.")
        return
    if len(features) < 2:
        st.info("Select at least two features.")
        return
    if analysis in ("Time difference", "Time dependent"):
        st.image(correlation_diagram(show_correlation=analysis == "Time dependent"), width="stretch")
    interval = archive["interval"]
    daily = interval == "1d"
    dependent = analysis == "Time dependent"
    if dependent:
        block_bars = st.number_input(
            "Correlation window (bars)", min_value=3, max_value=1000000, value=20 if daily else 100, step=1
        )
        lag = st.number_input("Time difference (bars)", 0, 1000000, 0, key="stability_lag")
        if not st.button("Calculate time dependence", type="primary"):
            return
    elif analysis == "Time difference":
        lag = st.number_input("Time difference (bars)", min_value=1, max_value=1000000, value=1)

    dates = (selected_day, last if dependent or daily else selected_day)
    try:
        history = feature_history(ticker, features, window, interval, data_file, dates)
        if daily and not dependent:
            history = history.iloc[:30]
    except ValueError as error:
        st.warning(str(error))
        return

    # Every pair uses exactly the same timestamps, including after the lookback.
    frame = history.replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 2:
        st.warning("Too few shared observations. Choose another date or shorten the lookback.")
        return
    if analysis == "Same time":
        show_map(correlation_matrix(frame, method), features)
        return

    delay = timedelta(minutes=interval_to_minutes(interval) * lag)
    if dependent:
        blocks = window_correlations(frame, method, delay, block_bars)
        if len(blocks) < 2:
            st.warning(
                "Choose an earlier date or shorter blocks. At least two complete blocks with three or more matched pairs each are needed."
            )
            return
        show_map(blocks.mean(axis=0), features, lag, blocks.std(axis=0, ddof=1))
    else:
        matrix, pairs = matched_correlation(frame, method, delay)
        if pairs < 2:
            st.warning("Too few matching timestamps. Shorten the delay or choose another date.")
        else:
            show_map(matrix, features, lag)


def show_map(matrix, features, lag=0, spread=None):
    fig = draw_map(matrix, features, lag, spread)
    try:
        image = BytesIO()
        fig.savefig(image, format="png", transparent=True, dpi=200, bbox_inches="tight")
        st.image(image.getvalue(), width="stretch")
    finally:
        plt.close(fig)
