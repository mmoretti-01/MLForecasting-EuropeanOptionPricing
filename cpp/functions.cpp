#include "functions.h"

#include <algorithm>
#include <cmath>

int rolling_volatility(const double* returns, int length, int window, double* output)
{
    double sum = 0, squares = 0;
    int missing = 0;

    // Count missing observations separately so the sums recover when they leave.
    auto update = [&](double value, int sign) {
        if (!std::isfinite(value)) {
            missing += sign;
            return;
        }
        sum += sign * value;
        squares += sign * value * value;
    };

    for (int i = 0; i < length; ++i) {
        if (i >= window) update(returns[i - window], -1);
        update(returns[i], 1);
        if (i + 1 < window) continue;

        double variance = (squares - sum * sum / window) / (window - 1);
        output[i + 1 - window] = missing ? NAN : std::sqrt(std::max(0.0, variance));
    }
    return length - window + 1;
}

int rolling_semivolatility(const double* returns, int length, int window, int positive, double* output)
{
    double squares = 0;
    int missing = 0;

    auto update = [&](double value, int sign) {
        if (!std::isfinite(value)) {
            missing += sign;
            return;
        }
        if (positive ? value > 0 : value < 0) squares += sign * value * value;
    };

    for (int i = 0; i < length; ++i) {
        if (i >= window) update(returns[i - window], -1);
        update(returns[i], 1);
        if (i + 1 < window) continue;

        output[i + 1 - window] = missing ? NAN : std::sqrt(std::max(0.0, squares / window));
    }
    return length - window + 1;
}

int rolling_correlation(const double* first, const double* second, int length, int window, double* output)
{
    double sum_x = 0, sum_y = 0, squares_x = 0, squares_y = 0, products = 0;
    int missing = 0;

    auto update = [&](int i, int sign) {
        double x = first[i], y = second[i];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            missing += sign;
            return;
        }
        sum_x += sign * x;
        sum_y += sign * y;
        squares_x += sign * x * x;
        squares_y += sign * y * y;
        products += sign * x * y;
    };

    for (int i = 0; i < length; ++i) {
        if (i >= window) update(i - window, -1);
        update(i, 1);
        if (i + 1 < window) continue;

        double numerator = window * products - sum_x * sum_y;
        double variance_x = window * squares_x - sum_x * sum_x;
        double variance_y = window * squares_y - sum_y * sum_y;
        int start = i + 1 - window;
        if (missing || variance_x <= 0 || variance_y <= 0)
            output[start] = NAN;
        else
            output[start] = std::clamp(numerator / std::sqrt(variance_x * variance_y), -1.0, 1.0);
    }
    return length - window + 1;
}
