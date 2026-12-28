"""Black-Scholes pricing and implied-volatility calculations."""

import math


def normal_cdf(value):
    return (1 + math.erf(value / math.sqrt(2))) / 2


def d1_d2(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility):
    volatility_time = volatility * math.sqrt(time_to_expiry)
    d1 = (math.log(spot_price / strike_price) + (risk_free_rate + volatility**2 / 2) * time_to_expiry) / volatility_time
    return d1, d1 - volatility_time


def call_price(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility):
    d1, d2 = d1_d2(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility)
    return spot_price * normal_cdf(d1) - strike_price * math.exp(-risk_free_rate * time_to_expiry) * normal_cdf(d2)


def put_price(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility):
    d1, d2 = d1_d2(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility)
    discounted_strike = strike_price * math.exp(-risk_free_rate * time_to_expiry)
    return discounted_strike * normal_cdf(-d2) - spot_price * normal_cdf(-d1)


def implied_volatility(market_price, spot_price, strike_price, time_to_expiry, risk_free_rate, option_type="call"):
    """Find the annual volatility that reproduces a feasible European quote."""
    if option_type not in ("call", "put") or min(spot_price, strike_price, time_to_expiry) <= 0:
        raise ValueError("Choose positive prices, a positive maturity and a call or put.")

    discounted_strike = strike_price * math.exp(-risk_free_rate * time_to_expiry)
    if option_type == "call":
        price = call_price
        lower, upper = max(0, spot_price - discounted_strike), spot_price
    else:
        price = put_price
        lower, upper = max(0, discounted_strike - spot_price), discounted_strike
    if not lower <= market_price < upper:
        raise ValueError(f"The {option_type} quote must be at least {lower:.6g} and below {upper:.6g}.")
    if market_price == lower:
        return 0.0

    low, high = 0.0, 1.0
    while price(spot_price, strike_price, time_to_expiry, risk_free_rate, high) < market_price:
        high *= 2

    for _ in range(60):
        volatility = (low + high) / 2
        if price(spot_price, strike_price, time_to_expiry, risk_free_rate, volatility) < market_price:
            low = volatility
        else:
            high = volatility
    return (low + high) / 2
