import datetime
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from smc_trader.engine import (
    EngineRuleConfig,
    aligned_entry_signal,
    display_signal,
    entry_block_reason,
    runner_reverse_flags,
    stop_hit,
    stop_hit_range,
    target_hit,
    target_hit_range,
)
from smc_trader.monitor import LiveMonitor


class TestEngineStateMachine(unittest.TestCase):
    def test_aligned_entry_signal_priority_and_conflicting_same_bar(self):
        # 3★ CISD overrides 2★ MSS and 1★ Sweep
        self.assertEqual(
            aligned_entry_signal("BULLISH", True, False, True, False, True, False),
            ("LONG", 3),
        )
        # 2★ MSS overrides 1★ Sweep
        self.assertEqual(
            aligned_entry_signal("BEARISH", False, False, False, True, False, True),
            ("SHORT", 2),
        )
        # Conflicting bull + bear flags on the same bar: BEARISH + sweep_low + sweep_high -> SHORT 1★!
        self.assertEqual(
            aligned_entry_signal("BEARISH", True, False, False, False, True, True),
            ("SHORT", 1),
        )
        # Trend NONE -> no entry even with strong signals
        self.assertEqual(
            aligned_entry_signal("NONE", True, True, True, True, True, True),
            (None, 0),
        )

    def test_display_signal_and_runner_reverse_flags(self):
        self.assertEqual(
            display_signal(False, True, True, False, True, True),
            ("SHORT", 3, "CISD_BEAR"),
        )
        self.assertEqual(
            display_signal(False, False, False, False, True, True),
            ("LONG", 1, "SWEEP_LOW"),
        )
        self.assertEqual(
            display_signal(False, False, False, False, False, False),
            (None, 0, None),
        )
        self.assertEqual(
            runner_reverse_flags(False, False, False, False, True, False),
            (True, False),
        )
        self.assertEqual(
            runner_reverse_flags(False, True, True, False, False, False),
            (True, True),
        )

    def test_entry_block_reason_covers_all_filters(self):
        cfg = EngineRuleConfig(
            ltf_minutes=5,
            isq_mode=True,
            time_filter=True,
            skip_session_end=True,
            min_signal_level=2,
        )
        # ISQ blocks first
        self.assertIn("當沖強平", entry_block_reason(cfg, 13 * 3600 + 35 * 60, False, True, 3))
        # Outside 09:00-11:00 entry window
        self.assertIn("非進場時段", entry_block_reason(cfg, 11 * 3600 + 5 * 60, False, True, 3))
        # Closing bar under skip_session_end
        self.assertIn("休市前最後一根", entry_block_reason(cfg, 10 * 3600, True, True, 3))
        # Low volatility
        self.assertIn("波動率不足", entry_block_reason(cfg, 10 * 3600, False, False, 3))
        # Signal level below minimum
        self.assertIn("訊號星級", entry_block_reason(cfg, 10 * 3600, False, True, 1))
        # All checks pass
        self.assertIsNone(entry_block_reason(cfg, 10 * 3600, False, True, 2))

    def test_price_level_hit_helpers(self):
        self.assertTrue(stop_hit("LONG", 30000.0, 29990.0))
        self.assertFalse(stop_hit("LONG", 30000.0, 30010.0))
        self.assertTrue(stop_hit("SHORT", 30000.0, 30010.0))
        self.assertTrue(target_hit("LONG", 30200.0, 30200.0))
        self.assertTrue(target_hit("SHORT", 29800.0, 29750.0))
        self.assertTrue(stop_hit_range("LONG", 30000.0, high=30050.0, low=29995.0))
        self.assertTrue(target_hit_range("SHORT", 29800.0, high=29900.0, low=29790.0))

    def test_live_monitor_aligned_entry_handles_conflicting_same_bar_like_backtester(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(LiveMonitor, "_init_history", return_value=None):
                mon = LiveMonitor(
                    preset="cand1",
                    mode="mock",
                    balance_file=f"{tmp}/bal.json",
                    rolling_cache_file=f"{tmp}/cache.csv",
                )
            mon.history_1m = [
                {
                    "ts": pd.Timestamp(datetime.datetime(2026, 6, 2, 10, 0) + datetime.timedelta(minutes=m)),
                    "open": 30000.0,
                    "high": 30020.0,
                    "low": 29980.0,
                    "close": 30000.0,
                    "volume": 300,
                }
                for m in range(5)
            ]
            # Outside bar has BOTH sweep_low and sweep_high while 30M trend is BEARISH -> MUST enter SHORT!
            fake_ltf = pd.DataFrame(
                [
                    {
                        "ts": pd.Timestamp("2026-06-02 10:00:00"),
                        "last_1m_ts": pd.Timestamp("2026-06-02 10:04:00"),
                        "open": 30000.0,
                        "high": 30060.0,
                        "low": 29940.0,
                        "close": 30000.0,
                        "trend_5m": "BEARISH",
                        "is_volatile": True,
                        "sweep_low": True,
                        "sweep_high": True,
                        "mss_bullish": False,
                        "mss_bearish": False,
                        "cisd_bullish": False,
                        "cisd_bearish": False,
                        "bullish_ob_low": np.nan,
                        "bullish_ob_high": np.nan,
                        "bearish_ob_high": 30070.0,
                        "bearish_ob_low": 30010.0,
                        "leg_low_1m": np.nan,
                        "leg_high_1m": 30100.0,
                        "confirmed_sl_1m": np.nan,
                        "confirmed_sh_1m": 30080.0,
                    }
                ]
            )
            with patch.object(mon.detector, "process_htf_structure", return_value=fake_ltf), patch.object(
                mon.detector, "process_ltf_signals", return_value=fake_ltf
            ):
                mon._analyze_and_print_state(trigger_actions=True)

            self.assertIsNotNone(mon.active_position)
            self.assertEqual(mon.active_position["direction"], "SHORT")
            self.assertEqual(mon.active_position["signal_level"], 1)


if __name__ == "__main__":
    unittest.main()
