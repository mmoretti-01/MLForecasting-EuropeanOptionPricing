"""Option pricing and Black–Scholes implied volatility controls."""

import math

import streamlit as st

from forecasting.results import show_kou_boundaries
from forecasting.storage import load_forecast
from options.black_scholes import call_price, implied_volatility, put_price
from options.kou.estimation import KouParameters
from options.kou.pricing import european_price
from heston_page import render_heston_options


def render_options_page():
    st.subheader("Option pricing")
    calculation = st.sidebar.radio("Calculation", ("Model value", "Implied volatility"))
    option_type = st.sidebar.selectbox("Option type", ("call", "put"))

    if calculation == "Implied volatility":
        st.caption("Infer the Black–Scholes volatility that reproduces a market option quote.")
        spot_price = st.sidebar.number_input("Underlying price", min_value=0.01, value=100.0)
        strike_price = st.sidebar.number_input("Strike price", min_value=0.01, value=100.0)
        time_to_expiry_days = st.sidebar.number_input("Days to expiry", min_value=1, value=30)
        risk_free_rate = st.sidebar.number_input("Risk-free rate (%)", min_value=0.0, value=4.0, step=0.1) / 100
        market_option_price = st.sidebar.number_input("Market option price", min_value=0.01, value=3.50, step=0.05)
        try:
            implied_vol = implied_volatility(market_option_price, spot_price, strike_price, time_to_expiry_days / 365, risk_free_rate, option_type)
        except ValueError as error:
            st.warning(str(error))
            return
        st.metric(f"Black–Scholes implied volatility · {option_type}", f"{implied_vol:.2%}")
        st.caption("This calculation uses the market quote and Black–Scholes; it does not use an ML forecast.")
        return

    pricing_model = st.sidebar.selectbox("Pricing model", ("Black–Scholes", "Kou", "Heston"))
    if pricing_model == "Heston":
        return render_heston_options(option_type)
    parameter_source = st.sidebar.radio("Parameter source", ("Saved forecast", "Manual inputs"))
    origin = None

    if parameter_source == "Saved forecast":
        task = "volatility" if pricing_model == "Black–Scholes" else "kou_parameters"
        saved = load_forecast(task)
        if saved is None:
            target = "Volatility" if task == "volatility" else "Kou parameter estimates"
            st.info(f"Open Forecasting and run {target} first. You can also choose Manual inputs.")
            return
        forecast = saved.latest_forecast if pricing_model == "Black–Scholes" else saved.final_test.last_forecast
        if pricing_model == "Kou":
            origin = st.sidebar.radio("Pricing date", ("Historical holdout", "Latest saved price"))
            show_kou_boundaries(saved.kou_boundary_counts, saved.kou_window_count)
            if origin == "Latest saved price":
                forecast = saved.latest_forecast
        st.sidebar.caption(f"{saved.settings.ticker} · {saved.settings.horizon} bars at {saved.interval}")
        model_name = st.sidebar.selectbox("Use forecast from", tuple(forecast.predictions))
        spot_price = float(forecast.spot_price)
        time_to_expiry_days = saved.final_test.horizon_days
        st.sidebar.metric("Underlying at forecast origin", f"{spot_price:.4f}")
        st.sidebar.caption(f"Forecast origin: {forecast.timestamp:%Y-%m-%d %H:%M} UTC · expiry: {forecast.target_end:%Y-%m-%d %H:%M} UTC")
    else:
        spot_price = st.sidebar.number_input("Underlying price", min_value=0.01, value=100.0)
        time_to_expiry_days = st.sidebar.number_input("Days to expiry", min_value=1, value=30)

    strike_price = st.sidebar.number_input("Strike price", min_value=0.01, value=spot_price)
    risk_free_rate = st.sidebar.number_input("Risk-free rate (%)", min_value=0.0, value=4.0, step=0.1) / 100
    market_option_price = st.sidebar.number_input("Market option quote (optional; 0 skips comparison)", min_value=0.0, value=0.0, step=0.05)
    time_to_expiry = time_to_expiry_days / 365

    if pricing_model == "Black–Scholes":
        if parameter_source == "Manual inputs":
            annual_volatility = st.sidebar.number_input("Annual volatility (%)", min_value=0.1, value=25.0, step=0.1) / 100
        else:
            period_volatility = max(0.0001, float(forecast.predictions[model_name]))
            annual_volatility = period_volatility * math.sqrt(365 / time_to_expiry_days)
            st.sidebar.metric("Predicted period volatility", f"{period_volatility:.4%}")
            st.sidebar.metric("Annualized Black–Scholes volatility", f"{annual_volatility:.2%}")
        price_function = call_price if option_type == "call" else put_price
        model_price = price_function(spot_price, strike_price, time_to_expiry, risk_free_rate, annual_volatility)
    elif parameter_source == "Saved forecast":
        predicted = forecast.predictions[model_name]
        parameters = KouParameters(
            annual_drift=0.0,
            annual_diffusion_volatility=predicted["future_annual_diffusion_volatility"],
            annual_jump_intensity=predicted["future_annual_jump_intensity"],
            upward_jump_probability=predicted["future_upward_jump_probability"],
            upward_jump_rate=predicted["future_upward_jump_rate"],
            downward_jump_rate=predicted["future_downward_jump_rate"],
        )
        model_price = european_price(spot_price, strike_price, time_to_expiry, risk_free_rate, parameters, option_type)
        if parameters.annual_jump_intensity > 5000 and not math.isclose(parameters.annual_jump_intensity, 5000):
            st.warning("The forecast exceeds the 5,000/year fitting limit. Regression can extrapolate beyond the fitted values.")
        st.sidebar.caption(f"Predicted annual jump rate: {parameters.annual_jump_intensity:.4g}; positive-jump probability: {parameters.upward_jump_probability:.3f}.")
    else:
        parameters = KouParameters(
            annual_drift=0.0,
            annual_diffusion_volatility=st.sidebar.number_input("Diffusion volatility (%)", min_value=0.1, value=25.0, step=0.1) / 100,
            annual_jump_intensity=st.sidebar.number_input("Jump intensity (per year)", min_value=0.001, value=2.0, step=0.1),
            upward_jump_probability=st.sidebar.number_input("Upward jump probability (%)", min_value=0.1, max_value=99.9, value=50.0, step=0.1) / 100,
            upward_jump_rate=st.sidebar.number_input("Upward jump rate (must be above 1)", min_value=1.0001, value=10.0, step=0.1),
            downward_jump_rate=st.sidebar.number_input("Downward jump rate", min_value=0.0001, value=10.0, step=0.1),
        )
        model_price = european_price(spot_price, strike_price, time_to_expiry, risk_free_rate, parameters, option_type)

    st.subheader(f"{pricing_model} model value")
    st.metric(f"{option_type.title()} model value", f"{model_price:.4f}")
    if pricing_model == "Kou":
        st.caption("Calculated deterministically with Kou’s European pricing formula; Fourier integration is used for extreme jump settings. No Monte Carlo sampling is used.")
        if parameter_source == "Saved forecast":
            st.caption("This experiment uses the predicted rolling estimate at expiry for the entire option lifetime. It assumes historical jump parameters also apply under risk-neutral pricing.")
    if market_option_price > 0:
        st.metric("Model value minus market quote", f"{model_price - market_option_price:+.4f}")
    else:
        st.caption("Enter a market option quote to compare it with this model value. Quotes are not fetched by the app.")
    if pricing_model == "Kou" and parameter_source == "Saved forecast" and origin == "Latest saved price":
        st.caption("The model uses all completed training periods. The price and expiry are based on the last saved bar, which may be stale.")
    elif parameter_source == "Saved forecast":
        st.caption("This uses the model refitted at the selected forecast origin. Enter a historical option quote from that forecast origin for a retrospective comparison.")
