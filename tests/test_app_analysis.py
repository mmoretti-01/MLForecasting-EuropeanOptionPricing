"""Regression checks using tiny, local candle archives."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor

from analysis.feature_correlations import matched_correlation, window_correlations
from app.periods import period_dates
from ml.models import make_model
from ml.prepare_data import feature_history
from plots.functions import basic, volatility
from plots.functions._period import visible_slice


class ChartTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "candles.npz"
        self.times = pd.date_range("2024-02-28 23:45", periods=40, freq="min", tz="UTC")
        close = 100 + np.sin(np.arange(len(self.times)))
        close[16] = np.nan
        np.savez(
            self.path,
            timestamps=self.times.astype(str).to_numpy(dtype=str),
            tickers=["ABC"],
            information=["Open", "High", "Low", "Close", "Volume"],
            interval="1m",
            data=[[close, close + 2, close - 1, close, np.arange(len(close))]],
        )

    def test_calendar_offsets_and_inclusive_bounds(self):
        start, end = period_dates("Last month", "2024-03-31T12:00Z")
        self.assertEqual(start, pd.Timestamp("2024-02-29T12:00Z"))
        self.assertIsNone(period_dates("All", end))
        self.assertEqual(visible_slice(self.times, self.times[[2, 9]]), slice(2, 10))
        with self.assertRaises(ValueError):
            visible_slice(self.times, self.times[[9, 2]])

    def test_feature_warmup_and_date_only_end(self):
        features = [
            "volume",
            "simple_return",
            "relative_volume",
            "rolling_volatility",
            "garman_klass_volatility",
            "past_signed_semivolatility",
        ]

        def history(dates):
            return feature_history("ABC", features, 5, "1m", self.path, dates)

        full = history(None)
        start, end = self.times[[19, 28]]
        pd.testing.assert_frame_equal(history((start, end)), full.loc[start:end])
        day = "2024-02-28"
        pd.testing.assert_frame_equal(history((day, day)), full.loc[day:day])

    def test_volatility_matches_full_history_across_gap(self):
        def lines(dates):
            with patch("matplotlib.figure.Figure.savefig", autospec=True) as save:
                volatility.plot_volatility("ABC", 5, "1m", self.path, dates=dates)
                return np.array([line.get_ydata() for line in save.call_args.args[0].axes[0].lines])

        full = lines(None)
        # One missing close before the requested start, then five warm-up bars.
        np.testing.assert_allclose(lines(self.times[[19, 28]].tolist()), full[:, 13:23], equal_nan=True)

    def test_missing_comparison_price(self):
        with self.assertRaisesRegex(ValueError, "ABC"):
            basic.compare_stocks(["ABC"], data_file=self.path, dates=(self.times[16], self.times[16]))


class AnalysisTests(unittest.TestCase):
    def test_exact_lags_and_block_boundaries(self):
        times = pd.date_range("2025-01-01", periods=12, freq="min", tz="UTC").delete(2)
        frame = pd.DataFrame({"price": np.arange(11), "volume": np.arange(11) ** 2}, index=times)
        delay = pd.Timedelta(minutes=1)
        _, count = matched_correlation(frame, "Pearson", delay)
        self.assertEqual(count, 9)
        blocks = window_correlations(frame, "Pearson", delay, 5)
        self.assertEqual(blocks.shape, (2, 2, 2))
        for i, block in enumerate(blocks):
            expected, count = matched_correlation(frame.iloc[i * 5 : i * 5 + 5], "Pearson", delay)
            self.assertEqual(count, 3 + i)
            np.testing.assert_allclose(block, expected)

    def test_invalid_model_does_not_fall_back_to_a_tree(self):
        for name in ("typo", "linear_regression"):
            with self.assertRaisesRegex(ValueError, "Unsupported model"):
                make_model(name, "direction", 3)

    def test_tree_models_match_target(self):
        for model in ("decision_tree", "random_forest", "gradient_boosting"):
            self.assertTrue(is_classifier(make_model(model, "direction", 3)))
            self.assertTrue(is_regressor(make_model(model, "return", 3)))
