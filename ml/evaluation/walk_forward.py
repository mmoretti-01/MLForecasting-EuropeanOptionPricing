"""Evaluate a task through chronological rolling or expanding folds."""

import pandas as pd

from data.time_utils import bars_to_days, interval_to_minutes
from data.stock_time import sessions_before
from ml.results import FinalTestResult, ValidationResult


def window_start(dataset, end, days):
    if "target_end" in dataset:
        return sessions_before(end, days)
    return end - pd.Timedelta(days=days)


def target_ends(dataset, duration):
    if "target_end" in dataset:
        return dataset["target_end"]
    return dataset["timestamp"] + duration


def non_overlapping(test, ends):
    """Count disjoint forecast intervals. Two intervals can share a boundary."""
    starts = pd.DatetimeIndex(test["timestamp"])
    finishes = pd.DatetimeIndex(ends.loc[test.index])
    next_start = starts.searchsorted(finishes)
    count = i = 0
    while i < len(starts):
        count += 1
        i = max(i + 1, next_start[i])
    return count


def training_data(dataset, cutoff, duration, validation, origin):
    """Only outcomes completed by the fit time can be used as labels."""
    if validation.mode not in ("rolling", "expanding") or (validation.mode == "rolling" and not validation.training_days):
        raise ValueError("Choose expanding history or provide a rolling training length.")
    times = dataset["timestamp"]
    eligible = target_ends(dataset, duration) <= cutoff
    if validation.training_days is not None:
        first_fold = window_start(dataset, origin, validation.evaluation_days)
        anchor = cutoff if validation.mode == "rolling" else first_fold
        eligible &= times >= window_start(dataset, anchor, validation.training_days)
    train = dataset[eligible]
    if len(train) < 2:
        raise ValueError(f"Too few completed examples at {cutoff}. Extend training history or shorten the horizon.")
    return train


def evaluate_walk_forward(dataset, train_task, features, target, horizon, interval, validation, progress_callback=None, origin=None):
    validation_folds = validation.validation_folds
    horizon_duration = pd.Timedelta(minutes=horizon * interval_to_minutes(interval))
    ends = target_ends(dataset, horizon_duration)
    final_end = origin if origin is not None else ends.iloc[-1]
    final_start = window_start(dataset, final_end, validation.final_test_days)
    validation_results = []

    for fold in range(validation_folds):
        days = validation.evaluation_days - fold * validation.test_days
        test_start = window_start(dataset, final_end, days)
        test_end = window_start(dataset, final_end, days - validation.test_days)
        train = training_data(dataset, test_start, horizon_duration, validation, final_end)
        test = dataset[(dataset["timestamp"] >= test_start) & (ends <= test_end)]
        if test.empty:
            raise ValueError(f"No complete forecast horizons in validation fold {fold + 1}. Extend the validation period.")
        scores = train_task(train, test, features, target)
        if progress_callback:
            progress_callback((fold + 1) / (validation_folds + 1), f"Completed validation fold {fold + 1} of {validation_folds}")
        result = ValidationResult(fold + 1, test["timestamp"].min(), test["timestamp"].max(), len(train), len(test),
                                  scores, non_overlapping(test, ends))
        validation_results.append(result)
        print(f"Validation fold {fold + 1}: training rows={len(train)}, test rows={len(test)}")
        for name, score in scores.items():
            print(f"{name}: {score:.4f}")

    print("Average validation scores:")
    average_scores = {}
    for name in validation_results[0].scores:
        if not all(name in result.scores for result in validation_results):
            continue
        average_scores[name] = sum(result.scores[name] for result in validation_results) / len(validation_results)
        print(f"{name}: {average_scores[name]:.4f}")

    train = training_data(dataset, final_start, horizon_duration, validation, final_end)
    test = dataset[(dataset["timestamp"] >= final_start) & (ends <= final_end)]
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
        non_overlapping=non_overlapping(test, ends),
        scores=final_scores,
        predictions=final_predictions,
        actual_values=test[target].to_numpy().tolist(),
        spot_prices=test["spot_price"].tolist() if "spot_price" in test else [],
        timestamps=test["timestamp"].tolist(),
        horizon_days=bars_to_days(horizon, interval_to_minutes(interval)),
    )
    return validation_results, average_scores, final_test
