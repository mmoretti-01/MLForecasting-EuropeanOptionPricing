"""Evaluate a task through chronological rolling or expanding folds."""

import pandas as pd

from data.time_utils import bars_to_days, interval_to_minutes
from ml.results import FinalTestResult, ValidationResult


def training_data(dataset, cutoff, duration, validation, origin):
    """Only outcomes completed by the fit time can be used as labels."""
    if validation.mode not in ("rolling", "expanding") or (validation.mode == "rolling" and not validation.training_days):
        raise ValueError("Choose expanding history or provide a rolling training length.")
    times = dataset["timestamp"]
    eligible = times + duration <= cutoff
    if validation.training_days is not None:
        first_fold = origin - pd.Timedelta(days=validation.evaluation_days)
        anchor = cutoff if validation.mode == "rolling" else first_fold
        eligible &= times >= anchor - pd.Timedelta(days=validation.training_days)
    train = dataset[eligible]
    if len(train) < 2:
        raise ValueError(f"Too few completed examples at {cutoff}. Extend training history or shorten the horizon.")
    return train


def evaluate_walk_forward(dataset, train_task, features, target, horizon, interval, validation, progress_callback=None, origin=None):
    validation_folds = validation.validation_folds
    horizon_duration = pd.Timedelta(minutes=horizon * interval_to_minutes(interval))
    test_duration = pd.Timedelta(days=validation.test_days)
    final_duration = pd.Timedelta(days=validation.final_test_days)
    final_end = origin if origin is not None else dataset["timestamp"].iloc[-1] + horizon_duration
    final_start = final_end - final_duration
    validation_start = final_start - validation_folds * test_duration
    validation_results = []

    for fold in range(validation_folds):
        test_start = validation_start + fold * test_duration
        test_end = test_start + test_duration
        train = training_data(dataset, test_start, horizon_duration, validation, final_end)
        test = dataset[(dataset["timestamp"] >= test_start) & (dataset["timestamp"] + horizon_duration <= test_end)]
        if test.empty:
            raise ValueError(f"No complete forecast horizons in validation fold {fold + 1}. Extend the validation period.")
        scores = train_task(train, test, features, target)
        if progress_callback:
            progress_callback((fold + 1) / (validation_folds + 1), f"Completed validation fold {fold + 1} of {validation_folds}")
        validation_results.append(ValidationResult(fold + 1, test["timestamp"].min(), test["timestamp"].max(), len(train), len(test), scores))
        print(f"Validation fold {fold + 1}: training rows={len(train)}, test rows={len(test)}")
        for name, score in scores.items():
            print(f"{name}: {score:.4f}")

    print("Average validation scores:")
    average_scores = {}
    for name in validation_results[0].scores:
        average_scores[name] = sum(result.scores[name] for result in validation_results) / len(validation_results)
        print(f"{name}: {average_scores[name]:.4f}")

    train = training_data(dataset, final_start, horizon_duration, validation, final_end)
    test = dataset[(dataset["timestamp"] >= final_start) & (dataset["timestamp"] + horizon_duration <= final_end)]
    if test.empty:
        raise ValueError("No complete forecast horizons in the final test. Extend the test period.")
    final_result = train_task(train, test, features, target, include_predictions=True)
    if isinstance(final_result, tuple):
        final_scores, final_predictions = final_result
    else:
        final_scores = final_result
        final_predictions = {}
    if progress_callback:
        progress_callback(1.0, "Completed final test")
    print(f"Final test: training rows={len(train)}, test rows={len(test)}")
    for name, score in final_scores.items():
        print(f"{name}: {score:.4f}")
    final_test = FinalTestResult(
        test_start=test["timestamp"].min(),
        test_end=test["timestamp"].max(),
        requested_days=validation.final_test_days,
        training_rows=len(train),
        test_rows=len(test),
        scores=final_scores,
        predictions=final_predictions,
        actual_values=test[target].to_numpy().tolist(),
        spot_prices=test["spot_price"].tolist() if "spot_price" in test else [],
        timestamps=test["timestamp"].tolist(),
        horizon_days=bars_to_days(horizon, interval_to_minutes(interval)),
    )
    return validation_results, average_scores, final_test
