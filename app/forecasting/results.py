"""Tables and diagnostics for walk-forward results."""

import pandas as pd
import streamlit as st

from ml.results import WalkForwardResult


def format_metric(task, value):
    if task == "direction":
        return f"{value:.1%}"
    if task == "return":
        return f"{value:.4f}%"
    if task == "kou_parameters":
        return f"{value:.5g}"
    return f"{value * 100:.4f}%"


def format_score(task, name, value):
    return f"{value:.4f}" if task == "volatility" and name.endswith("QLIKE") else format_metric(task, value)


def compact_metric_name(name):
    if " · " in name:
        return name
    if "median return" in name.lower():
        return "Median baseline"
    if "zero return" in name.lower():
        return "Zero baseline"
    if "majority direction" in name.lower():
        return "Majority baseline"
    if "persistence volatility" in name.lower():
        return "Persistence baseline"
    if "har-rv" in name.lower():
        return "HAR-RV"
    if name.startswith("Decision Tree"):
        return "Decision Tree"
    if name.startswith("Logistic Regression"):
        return "Logistic Reg."
    if name.startswith("Linear Regression"):
        return "Linear Reg."
    return name


def show_kou_boundaries(counts, windows):
    if counts:
        details = ", ".join(f"{name.replace('_', ' ')} ({count}/{windows})" for name, count in counts.items())
        st.warning(f"Kou estimates reached fitting limits. Low errors may reflect these limits. {details}")


def show_origin_forecast(task, forecast):
    st.subheader("Forecast at selected origin")
    st.caption(f"{forecast.timestamp:%Y-%m-%d %H:%M} → {forecast.target_end:%Y-%m-%d %H:%M} UTC · "
               f"Spot {forecast.spot_price:,.4f} · refitted on completed outcomes")

    def display(value):
        if task == "direction":
            return "Up" if value else "Flat or down"
        return f"{value:.4%}"

    rows = []
    for model, prediction in forecast.predictions.items():
        row = {"Model": model.replace("_", " ").title(), f"Predicted {task}": display(prediction)}
        if task == "return":
            row["Expected price"] = forecast.spot_price * (1 + prediction)
        if forecast.actual is not None:
            row["Realised"] = display(forecast.actual)
            if task == "return":
                row["Actual price"] = forecast.spot_price * (1 + forecast.actual)
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")
    if forecast.actual is None:
        st.caption("No complete realised outcome is available for this horizon.")
    if task == "volatility":
        st.caption("Volatility covers the forecast period. Pricing and strategy annualise it.")


def render_ml_results(results: WalkForwardResult):
    task = results.settings.task
    final_test = results.final_test
    final_scores = final_test.scores
    if results.garch_failed:
        st.warning("GARCH did not converge on at least one fit. Failed fits and incomplete validation averages are omitted.")
    if task != "kou_parameters" and results.latest_forecast:
        show_origin_forecast(task, results.latest_forecast)
    if task == "kou_parameters":
        rows = []
        for name, value in final_scores.items():
            model_name, parameter_name = name.split(" · ")
            parameter_name = parameter_name.removesuffix(" MAE")
            row = next((item for item in rows if item["Parameter"] == parameter_name), None)
            if row is None:
                row = {"Parameter": parameter_name}
                rows.append(row)
            row[model_name] = format_metric(task, value)
        st.subheader("Final holdout: Kou parameter MAE")
        show_kou_boundaries(results.kou_boundary_counts, results.kou_window_count)
        st.caption("Lower is better. Persistence uses the current estimate at each forecast date. Scores measure rolling parameter errors, not option price errors.")
        st.dataframe(rows, hide_index=True, width="stretch")
    elif task == "volatility":
        rows = {}
        for name, value in final_scores.items():
            model_name, metric_name = name.split(" · ")
            rows.setdefault(model_name, {"Model": model_name})[metric_name] = format_score(task, name, value)
        st.subheader("Final holdout comparison")
        st.caption("MAE is measured in volatility units. Lower QLIKE is better for variance forecasts.")
        st.dataframe(list(rows.values()), hide_index=True, width="stretch")
    else:
        benchmark_scores = [(name, value) for name, value in final_scores.items() if "baseline" in name.lower() or "benchmark" in name.lower()]
        baseline_score = benchmark_scores[0][1]
        model_scores = [(name, value) for name, value in final_scores.items() if "baseline" not in name.lower() and "benchmark" not in name.lower()]
        st.subheader("Final holdout test: benchmarks vs models")
        metric_columns = st.columns(len(benchmark_scores) + len(model_scores))
        for column, (name, value) in zip(metric_columns, benchmark_scores):
            with column:
                st.metric(name, format_metric(task, value))
        for column, (name, value) in zip(metric_columns[len(benchmark_scores):], model_scores):
            improvement = value - baseline_score if task == "direction" else baseline_score - value
            improvement *= 100 if task in {"direction", "volatility"} else 1
            with column:
                if abs(improvement) < 0.005:
                    st.metric(name, format_metric(task, value), delta="No change vs baseline", delta_color="off")
                else:
                    st.metric(name, format_metric(task, value), delta=f"{improvement:+.2f} pp vs baseline")

    task_label = "Kou parameter estimates" if task == "kou_parameters" else task.title()
    st.caption(
        f"{results.settings.ticker} · {task_label} · {results.settings.horizon} {results.interval} bars · "
        f"Features: {', '.join(results.features)}"
    )
    test_start = final_test.test_start
    test_end = final_test.test_end
    st.caption(
        f"Final test window: {test_start:%Y-%m-%d %H:%M} to {test_end:%Y-%m-%d %H:%M} UTC "
        f"({final_test.requested_days} requested days)"
    )
    detail_columns = st.columns(3)
    detail_columns[0].metric("Training rows", f"{final_test.training_rows:,}")
    detail_columns[1].metric("Test rows", f"{final_test.test_rows:,}")

    detail_columns[2].metric("Non-overlapping windows", f"{final_test.non_overlapping:,}",
                             help="How many forecast periods fit without overlap. Scores use every test row.")
    if task == "kou_parameters":
        forecast = final_test.last_forecast
        forecast_rows = []
        for target, actual in forecast.actual.items():
            row = {"Parameter": target.removeprefix("future_"), "Rolling estimate at expiry": format_metric(task, actual)}
            row.update({name.replace("_", " ").title(): format_metric(task, values[target]) for name, values in forecast.predictions.items()})
            forecast_rows.append(row)
        st.subheader("Last holdout forecasted Kou parameters")
        st.dataframe(forecast_rows, hide_index=True, width="stretch")
        st.caption(f"Forecast origin: {forecast.timestamp:%Y-%m-%d %H:%M} UTC · forecast period ends: {forecast.target_end:%Y-%m-%d %H:%M} UTC")

    with st.expander("Validation folds and final holdout"):
        st.caption("Accuracy is higher-is-better; MAE is lower-is-better. Each date range shows the first and last test observations.")
        fold_rows = []
        for fold in results.validation_folds:
            row = {
                "Fold": f"Validation {fold.fold}",
                "Test window": f"{fold.test_start:%b %d}–{fold.test_end:%b %d, %Y}",
                "Train rows": f"{fold.training_rows:,}",
                "Test rows": f"{fold.test_rows:,}",
                "Non-overlapping": fold.non_overlapping,
            }
            row.update({compact_metric_name(name): format_score(task, name, value) for name, value in fold.scores.items()})
            fold_rows.append(row)
        average_row = {"Fold": "Average", "Test window": "—", "Train rows": "—", "Test rows": "—"}
        average_row.update({compact_metric_name(name): format_score(task, name, value) for name, value in results.validation_average.items()})
        fold_rows.append(average_row)
        final_row = {
            "Fold": "Final holdout",
            "Test window": f"{test_start:%b %d}–{test_end:%b %d, %Y}",
            "Train rows": f"{final_test.training_rows:,}",
            "Test rows": f"{final_test.test_rows:,}",
            "Non-overlapping": final_test.non_overlapping,
        }
        final_row.update({compact_metric_name(name): format_score(task, name, value) for name, value in final_scores.items()})
        fold_rows.append(final_row)
        st.dataframe(fold_rows, hide_index=True, width="stretch")


def render_volatility_comparison(results):
    st.subheader("Realized volatility model comparison")
    if any(result.garch_failed for result in results.values()):
        st.warning("Some GARCH fits did not converge. Failed fits and incomplete validation averages are omitted.")
    st.caption("MAE is measured in volatility units. QLIKE scores variance forecasts. Lower is better for both metrics.")
    st.caption("Within each horizon, every model uses identical walk-forward folds and final test dates. Each horizon has its own forecast origins so its outcomes are fully observed.")
    for section, score_key in (("Average validation scores", "validation_average"), ("Final holdout scores", "final_test")):
        rows = {}
        column_scores = {}
        for horizon, result in results.items():
            scores = result.validation_average if score_key == "validation_average" else result.final_test.scores
            for name, value in scores.items():
                model_name, metric_name = name.split(" · ")
                row = rows.setdefault(model_name, {"Model": model_name})
                column = f"{horizon} {metric_name}"
                row[column] = format_score("volatility", name, value)
                column_scores.setdefault(column, {})[model_name] = value

        def highlight_best_and_worst(row):
            styles = []
            for column in row.index:
                values = column_scores.get(column, {})
                value = values.get(row["Model"])
                if value is None:
                    styles.append("")
                elif value == min(values.values()):
                    styles.append("background-color: #174b35; color: #b7f5ce")
                elif value == max(values.values()):
                    styles.append("background-color: #572b30; color: #ffc0c5")
                else:
                    styles.append("")
            return styles

        st.markdown(f"**{section}**")
        table = pd.DataFrame(list(rows.values()))
        st.dataframe(table.style.apply(highlight_best_and_worst, axis=1), hide_index=True, width="stretch")
    st.dataframe([{"Horizon": label, "Test rows": run.final_test.test_rows, "Non-overlapping": run.final_test.non_overlapping}
                  for label, run in results.items()], hide_index=True)
    holdout_windows = ", ".join(f"{horizon}: {result.final_test.test_start:%Y-%m-%d}–{result.final_test.test_end:%Y-%m-%d} UTC" for horizon, result in results.items())
    st.caption(f"Final holdout windows by horizon · {holdout_windows}")
