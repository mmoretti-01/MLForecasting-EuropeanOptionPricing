"""Streamlit smoke tests. No downloads or saved market history required."""

import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app"


class ViewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        archive = patch("data.option_data.OPTIONS_DIR", Path(folder.name))
        archive.start()
        self.addCleanup(archive.stop)
        paths = patch.object(sys, "path", [str(APP), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        self.app = AppTest.from_file(str(APP / "app.py"), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def click(self, label):
        next(button for button in self.app.button if button.label == label).click().run()
        self.assertFalse(self.app.exception)

    def test_invalid_market_clears_previous_setup(self):
        self.click("Strategy")
        self.click("Simulated market")
        self.app.number_input(key="sim_spot").set_value(92000.0).run()
        self.click("Constraints")
        self.click("Market & forecast")
        self.assertEqual(self.app.number_input(key="sim_spot").value, 92000.0)
        next(item for item in self.app.number_input if item.label == "Minimum strike").set_value(140000.0).run()
        self.assertTrue(self.app.warning)
        self.click("Results")
        self.assertTrue(self.app.info)
        self.assertFalse(self.app.metric)

    def test_empty_underlying_clears_portfolio(self):
        self.click("Strategy")
        self.click("Portfolio editor")
        self.click("Results")
        self.assertTrue(self.app.metric)
        self.click("Configuration")
        self.app.text_input(key="editor_ticker").set_value("").run()
        self.click("Results")
        self.assertFalse(self.app.metric)

    def test_no_trade_without_settlement_columns(self):
        # The backtester only records settlement data for positions it opens.
        app = AppTest.from_string("""
import pandas as pd
from backtesting_page import show_results
show_results(pd.DataFrame([dict(Entry=pd.Timestamp('2025-01-01', tz='UTC'),
    Expiry=pd.Timestamp('2025-01-10', tz='UTC'), Status='No trade',
    Net=0., Expected=0., Reason='No positive edge')]))
""").run()
        self.assertFalse(app.exception)
        self.assertIn("No-trade observations", [heading.value for heading in app.subheader])
