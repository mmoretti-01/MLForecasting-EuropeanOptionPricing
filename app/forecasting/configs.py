"""Select a reusable setup or save the current Forecasting controls."""

import streamlit as st

from ml.config import ForecastConfig, delete_config, load_configs, save_config


def choose_config(ticker, task, interval):
    try:
        configs = load_configs()
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.sidebar.warning(f"Could not read forecast configurations. {error}")
        return None
    choices = {c.name: c for c in configs if (c.ticker, c.task, c.interval) == (ticker, task, interval)}
    name = st.sidebar.selectbox("Forecast configuration", [None, *choices], format_func=lambda value: value or "Custom settings",
                                key=f"forecast_config_{ticker}_{task}_{interval}", persist_state="page")
    config = choices.get(name)
    if config:
        st.sidebar.caption(f"{ticker} · {interval} · {config.selected_model.replace('_', ' ').title()} · {config.window} bars")
        st.sidebar.caption("Features · " + ", ".join(config.features))
    if configs:
        with st.sidebar.popover("Delete configuration"):
            labels = [f"{c.name} · {c.ticker} · {c.task} · {c.interval}" for c in configs]
            index = configs.index(config) if config else None
            selected = st.selectbox("Saved configurations across all markets", labels, index=index, placeholder="Choose a configuration")
            if selected:
                target = configs[labels.index(selected)]
                st.warning(f"Permanently delete {selected}?")
                if st.button("Confirm deletion", key=f"delete_{selected}"):
                    try:
                        delete_config(target)
                    except (OSError, ValueError, TypeError, KeyError) as error:
                        st.error(f"Could not delete configuration. {error}")
                    else:
                        st.session_state.config_deleted = selected
                        st.rerun()
    if "config_deleted" in st.session_state:
        st.sidebar.success(f"Deleted {st.session_state.pop('config_deleted')}.")
    return config


def save_controls(forecast, interval, validation, models):
    with st.expander("Save forecast configuration"):
        st.caption("Keep the model and training settings. Choose the forecast date and horizon separately on each run.")
        options = list(models.names)
        if forecast.task == "volatility":
            options.extend(["persistence", "ewma", "garch"])
            if forecast.har_windows_days:
                options.append("har-rv")
        with st.form("save_forecast_config"):
            name = st.text_input("Configuration name").strip()
            selected = st.selectbox("Model for strategy", options, format_func=lambda value: value.replace("_", " ").title())
            if not st.form_submit_button("Save configuration"):
                return
        if not name or name == "Custom settings":
            st.warning("Enter a distinct configuration name.")
            return
        config = ForecastConfig(name, forecast.ticker, forecast.task, interval, forecast.window, forecast.features,
                                forecast.har_windows_days, validation, models, selected)
        try:
            save_config(config)
        except (OSError, ValueError, TypeError, KeyError) as error:
            st.warning(f"Could not save configuration. {error}")
            return
        st.session_state.config_saved = name
        st.rerun()
