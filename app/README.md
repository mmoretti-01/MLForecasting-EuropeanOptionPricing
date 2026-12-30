# No Idea

Install the project's dependencies from the Quant folder:

```bash
python -m pip install -r requirements.txt
```

Start the local browser app from the Quant folder:

```bash
python -m streamlit run app/app.py
```

Streamlit prints a local address and normally opens it in your browser. The app starts on **Strategy**. Choose
**Archive** to select stocks or crypto, tickers, bar interval, and how much
history to keep. Plot and ML pages read the saved archive, so run **Update
archive** there when you want to download or extend data. For ML, a progress
bar reports completed validation and final test runs. Option pricing separates
Black–Scholes implied volatility from Black–Scholes, Kou and Heston model values.
Under **Forecasting**, run **Volatility** for Black–Scholes, **Kou parameter
estimates** for Kou, or **Heston → Parameter estimates** for Heston. The
session keeps the latest successful run for each of these three tasks.
Changing ticker and running the same task replaces its previous result.
Volatility comparisons and accumulated variance forecasts stay separate.

Under **Option pricing**, choose the matching model and **Saved forecast**.
Check the ticker, pricing date and expiry before comparing quotes. Kou also
offers the latest saved bar, and Heston lets you select a valid test date.
Manual pricing and historical Heston estimates work without a saved forecast.

Choose **Strategy** for manual expiration analysis without an archive.
Start with a covered call, protective put, long straddle or an empty custom
portfolio. Edit the table to change positions, add a row at the bottom or
select rows to delete. Changing strategy replaces the table. Use **Reset
example** to rebuild a preset at the current spot. All premiums are examples.

The expiration chart updates with the table. Hover to inspect values or
toggle individual legs, payoff, strikes and break-even prices. Clear
**Automatic range** in the sidebar to choose your own price limits.

Choose **Strategy → FEM playground** to explore simulated Black–Scholes
call premiums and a separate lognormal forecast. The market, forecast and
strike grid are shared across two modes. Set the entry fee per call and the
full bid–ask spread as a percentage of midpoint. Both default to zero.
The app nets calls by strike, buys at the ask and sells at the bid.
The fee applies on both sides, once at entry. All portfolio P&L includes
these costs. Unit hat edges and shape efficiency use midpoints.

- **Manual** lets you edit signed payoff heights. The boundary heights stay at zero.
- **Optimal** maximises expected profit with two choices. **Trading limits**
  caps the absolute net number of calls at each strike and the worst
  portfolio loss at expiration, including the net premium. Quantities may be
  fractional. **Max gross purchase cost** caps spending on long calls including fees
  without deducting sale proceeds. Enable **Limit gross purchase cost** to set it.
  The model ignores margin requirements. **L² norm**
  optimises before costs and limits gross payoff size only.

Switching modes preserves your edits and limits. Changing the grid resets the
manual weights. **Quotes, replication and unit hats** shows the positions for
the active mode. In **Optimal**, open **Densities & payoff shape** to
overlay the manual payoff. In simulation, choosing **Market forward** and
**Market implied** gives zero expected profit before trading costs.
Historical portfolios use the individual bid and ask quotes even when
the forecast matches the forward and ATM volatility.

### Forecast moments in the FEM playground

The lognormal forecast computes the first two payoff moments analytically.
P&L standard deviation uses the same forecast as expected profit. Fixed entry
costs shift the mean and leave standard deviation unchanged for fixed weights.

To use another continuous forecast in Python, wrap its density in
`NumericalForecast` or implement `interval_moments(strikes)`. Return three
arrays with the integrals of 1, s and s² against the forecast on each
adjacent strike interval. Include the interval probability in each integral.
The plots and outcome probabilities also use `distribution.pdf`, `cdf` and `ppf`.

```python
from scipy.stats import uniform
from portfolio.forecasts import NumericalForecast
from portfolio.fem import PayoffBasis, ForecastMoments, MarketQuotes, TradingLimits, optimise

basis = PayoffBasis(80, 100, 4)
forecast = NumericalForecast(uniform(loc=75, scale=30))
moments = ForecastMoments.from_forecast(basis, forecast)
market = MarketQuotes.simulated([12, 8, 4.5, 2, 0.25], fee=0.01, spread=0.01)
limits = TradingLimits(max_quantity=0.8, max_loss=1, max_purchase=5)
result = optimise(basis, market, moments, limits)
print(result.expected_profit, result.standard_deviation)
```

**Forecast risk at expiry** shows the probabilities of profit, loss and
break-even. Adjust confidence to inspect Value at Risk and Expected Shortfall
for the selected trades. At 95%, Expected Shortfall averages the worst 5%
of losses, taking only the required share of any tie at the cutoff. Both
metrics use signed loss (negative P&L) and include entry costs. Changing the
confidence level does not change the optimiser.

Under **Optimal → Trading limits**, enable **Limit P&L standard deviation**
to cap forecast risk at expiry. The limit defaults to 500 when enabled.
Zero selects no trade. The original linear solution is kept if it fits.
Otherwise Clarabel solves the same problem with a second-order cone constraint
on standard deviation. The displayed multiplier measures the local value of
one extra unit of variance. Multiply it by twice the standard deviation limit
for the marginal value of increasing the limit by one currency unit.

Open **Efficient frontier** to compare expected profit after costs with
P&L standard deviation. The app samples 21 risk budgets from zero to the
optimum without a risk cap and adds the current and manual risk levels
when inside that range. The slider previews a payoff without changing
your trades. In Manual and L² modes the frontier uses the last saved
trading limits or their defaults. Portfolios outside those limits are
labelled separately. The curve is computed on opening the tab and cached.

Open **Scenario analysis** to vary the forecast mean and annual volatility
while holding the positions, expiry and entry costs fixed. Enter absolute
bounds. The axes show changes from the original forecast in price units
and percentage points. Hover for absolute values. Choose exact expected
profit, a Taylor approximation, absolute approximation error or P&L
standard deviation. The black break-even curve and dashed blue risk
limit use exact grid values wherever the levels cross the grid. The risk
limit applies in Optimal mode with Trading limits enabled. Grid area
does not measure the probability of a forecast error.

### Historical option snapshots

Open **Archive → Options**, choose BTC or ETH and set a historical date range.
**Fetch missing option snapshots** requests only completed first days of
the month from the free [Tardis Deribit archive](https://docs.tardis.dev/historical-data-details/deribit).
The app streams the [ticker replay](https://docs.tardis.dev/api/http-api-reference)
from 07:59 up to 08:00 UTC by default. Choose 5 or 10 minutes for a longer replay.
Changing replay length affects new downloads only.
Each completed day becomes one
`data/local/options/BTC/YYYY-MM-DD.parquet` file (or the ETH equivalent).
Existing days are skipped. Browsing and changing filters work offline.

Keep the latest exchange update for each unexpired inverse option
received in the replay window. The maximum supported age is 10 minutes. A missing bid or ask stays missing.
The five-minute default age limit is applied on read using exchange time.
This measures ticker freshness, not the age of an individual standing order.
The provider's underlying reference can be a future. Strike is in USD and
premiums are in the base coin.

```python
import pandas as pd
from data.option_data import OptionData

data = OptionData("BTC", max_age_minutes=5)
print(data.available_horizons())
entry = data.timestamps[-1]
expiry = data.snapshot(entry).expiration.min()
chain = data.option_chain(entry, expiry)
bids = chain.calls.bid_price.to_numpy()
```

For a fixed seven-day test, request exactly `entry + pd.Timedelta(days=7)`.
Skip missing expiries. An available horizon counts a date with at least
one eligible contract, without testing liquidity or portfolio feasibility.

Use the saved calls in the FEM optimiser with a USD index price observed
at entry. Historical Strategy and Backtesting default to 0.03% of entry
spot, capped at 12.5% of the execution premium on each side. The rate
is an editable assumption across dates. Choose fixed USD per call to
reproduce earlier runs without the cap. Delivery fees are separate.

```python
from portfolio.fem import MarketQuotes, PayoffBasis

basis = PayoffBasis.from_strikes(chain.strikes)
market = MarketQuotes.from_chain(chain, index_price, fee_rate=0.0003)
```

Pass this basis and market to `optimise` or `efficient_frontier`. Purchases
use the ask and sales use the bid. A missing side blocks that direction.
If a traded strike lacks a midpoint, the spread cost is unknown but the
net entry cost still uses the available quote. Each buy is capped by the displayed ask size and each sale by the bid
size. The optimiser also applies the global quantity cap.

Under Strategies → FEM Playground → Historical market, select a saved
observation and expiry. The last completed Binance BTCUSDT or ETHUSDT close
within one bar of entry supplies a USD proxy (1 USDT ≈ 1 USD). Override
it with the Deribit index if available. If no local close qualifies, fetch
one minute into the current session or enter a price manually. The playground uses USD accounting. Historical buys and sales use an
editable increment (default 0.1 BTC contracts or 1 ETH contract). Confirm
the historical trading rules before relying on these assumptions.
The dashed pricing density uses a forward and interpolated ATM mark IV.
Only the forecast density enters the objective.
It does not replay fills or model coin settlement.

### Forecast at a chosen time

For Direction, Return or Volatility, choose the latest close, a custom
UTC timestamp, or a saved BTC or ETH option snapshot. A snapshot sets the
horizon from its expiry. Otherwise choose bars or days. The spot archive
must cover the origin and enough earlier data for features and training.

Stock forecasts count completed regular US trading bars. One trading
day means a normal session of bars (390 one-minute bars or seven hourly
bars). Short sessions may carry that horizon into the next session.
Training and test days count exchange sessions. The final test ends at the selected origin. Validation folds precede it.
Each fold fits once. Expanding keeps the first training date fixed, while
rolling keeps the training length fixed. A training example is eligible
only when its entire outcome is known at fit time.

After scoring, the app refits at the origin. For example, a seven-day
forecast on 14 February can use outcomes through 14 February. Its own
outcome through 21 February appears only if available. Pick the model
manually using the validation results. The final test measures performance
independently when kept out of model selection.

### Saved forecasts in the FEM Playground

Run Return and/or Volatility in Forecasting. The session keeps the latest
run of each task. Choose **Saved forecast** independently for price
or volatility. For a volatility-only forecast, keep **Market forward**
as the expected terminal price. The simulated market uses the selected forecast
origin, its spot and the selected horizon. Combining two models requires
matching tickers, origins and expiries. A historical
chain requires matching BTCUSDT or ETHUSDT predictions at the exact
observation time with a horizon ending at expiry.

The terminal mean uses entry spot times (1 + predicted simple return).
The annual volatility input is predicted period realised volatility
divided by the square root of the horizon in years. This approximates
the terminal distribution with a lognormal model.

For a chosen origin, feature preparation stops at the observation and
includes the training, validation and holdout periods plus the required
lookback. EWMA also uses earlier closes to preserve its initial state.
Forecasting reads the realised path after prediction. Strategy requests
only the predictions.

Scores use every eligible forecast. The non-overlapping count shows how
many forecast intervals fit without sharing returns. It does not imply
statistical independence. If GARCH fails to converge, its failed fit is
omitted and its validation average requires every fold to succeed.

### Reusable forecast configurations

In Forecasting, choose Return or Volatility and **Custom settings**.
Open **Save forecast configuration**, enter a name and choose the model
to use for a strategy. All comparison models and walk-forward settings
are retained. The local file `data/local/forecast_configs.json` contains
settings only.

Select a saved configuration in the sidebar for the same ticker, target
and bar interval. Choose a new origin and horizon, then run the analysis.
If the saved windows are too short for the horizon, choose a shorter
horizon or create a new configuration. In the historical FEM Playground choose **Forecast configuration**
for expected price, volatility or both. Select the matching configurations
and click **Run forecast**. Changing trading limits reuses the predictions.
**Saved forecast** continues to use the latest Forecasting run in this session.

### Historical outcomes

Under **Archive → Options**, use **Update delivery prices** to save
[Deribit delivery prices](https://docs.deribit.com/api-reference/market-data/public-get_delivery_prices)
for the selected coin from the earliest saved observation. Strategy reads
these locally after constructing the portfolio. When unavailable it labels
the Binance close at the exact expiry timestamp as a USD proxy.

The P&L curve includes net entry costs. The historical marker also deducts
an estimated [delivery fee](https://support.deribit.com/hc/en-us/articles/25944746248989-Fees)
on each net call position. Friday expiries assume 0.015% of settlement
capped at 12.5% of intrinsic value. Other expiries assume daily exemption.
This approximation does not reconstruct historical fee schedules. The
optimiser, expected P&L and risk limits exclude delivery fees.

### Backtesting

Select **Backtesting** and choose a coin, forecast sources and fixed trading
limits. The preferred expiry defaults to 14 days. Each observation uses
the closest eligible expiry from 11 through 18 days, with earlier dates
winning ties. To require one exact expiry set all three inputs equal.
The actual expiry determines each forecast horizon. Saved models use the
same walk-forward procedure as Strategy, including the final refit.

**Run backtest** evaluates the local snapshots in chronological order.
The comparison uses P&L before delivery fees. The cumulative chart and
maximum drawdown use net results at settlement, starting at zero. They
cannot show losses between entry and expiry. Each portfolio receives
the same limits even when a wider expiry range allows overlap. Skipped
observations have no effect on the totals. A no-trade decision earns zero.

In **Backtesting → Volatility**, choose a saved configuration or a direct
benchmark. Persistence uses the preceding horizon of realised volatility.
EWMA applies the existing daily decay to all closes through entry.
HAR-RV and GARCH use saved training windows or custom windows. Custom
folds and the final test each span one day more than the maximum horizon.
HAR-RV uses the saved HAR windows when present and otherwise 1, 7 and 30 days.

**Why no trade?** checks whether removing the lot increment allows a
profitable portfolio, then whether also removing entry fees helps. Prices,
sizes and risk limits stay fixed. These comparisons never change the actual
backtest trades or use realised outcomes to choose positions.
