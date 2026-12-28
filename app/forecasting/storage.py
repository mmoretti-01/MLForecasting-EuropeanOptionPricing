"""Keep the latest successful run for each pricing task in this session."""

from dataclasses import dataclass

import pandas as pd
import streamlit as st


@dataclass
class HestonForecast:
    ticker: str
    horizon_days: int
    block_hours: int
    estimates: pd.DataFrame
    prices: pd.Series
    predictions: dict[str, pd.DataFrame]


def save_forecast(task, result):
    st.session_state[f"forecast_{task}"] = result


def load_forecast(task):
    return st.session_state.get(f"forecast_{task}")
