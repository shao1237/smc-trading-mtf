import datetime
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from smc_trader.backtester import Backtester
from smc_trader.monitor import LiveMonitor


def _make_monitor(tmp_dir: str, preset: str = "cand1", mode: str = "shioaji", **kwargs) -> LiveMonitor:
    bal = os.path.join(tmp_dir, f"bal_{mode}_{preset}.json")
    cache = os.path.join(tmp_dir, f"cache_{mode}_{preset}.csv")
    with patch.object(LiveMonitor, "_init_history", return_value=None):
        mon = LiveMonitor(
            preset=preset,
            mode=mode,
            balance_file=bal,
            rolling_cache_file=cache,
            **kwargs,
        )
    return mon


class TestParityAndPresetIsolation(unittest.TestCase):
    def test_100_percent_parameter_parity_for_cand1_and_cand2(self):
        shared_attrs = [
            "preset",
            "htf_minutes",
            "ltf_minutes",
            "time_filter",
            "entry_mode",
            "sl_mode",
            "tp_mode",
            "tp1_rr",
            "default_rr",
            "sl_scale_mode",
            "min_sl_pct",
            "max_sl_pct",
            "min_sl_points",
            "max_sl_points",
            "max_pending_bars",
            "order_lots",
            "max_position_lots",
            "min_signal_level",
            "isq_mode",
            "add_on_mode",
            "point_value",
            "slippage",
            "commission",
            "tax_rate",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for preset in ("cand0", "cand1", "cand2"):
                for pv in (50.0, 10.0):
                    contract = "TMFR1" if pv == 10.0 else "MXFR1"
                    bt = Backtester(preset=preset, point_value=pv)
                    mon = _make_monitor(tmp, preset=preset, mode="mock", contract_code=contract)
                    for attr in shared_attrs:
                        self.assertEqual(
                            getattr(bt, attr),
                            getattr(mon, attr),
                            f"Mismatch on {attr} for preset={preset}, contract={contract}",
                        )

    def test_preset_isolated_balance_files_and_micro_contract_pnl(self):
        with patch.object(LiveMonitor, "_init_history", return_value=None), patch.object(
            LiveMonitor, "_init_balance_file", return_value=None
        ):
            m0 = LiveMonitor(preset="cand0", mode="shioaji", contract_code="MXFR1")
            m1 = LiveMonitor(preset="cand1", mode="shioaji", contract_code="MXFR1")
            m2 = LiveMonitor(preset="cand2", mode="shioaji", contract_code="TMFR1")

        self.assertTrue(m0.balance_file.endswith("balance_shioaji_cand0_mxfr1.json"))
        self.assertTrue(m1.balance_file.endswith("balance_shioaji_cand1_mxfr1.json"))
        self.assertTrue(m2.balance_file.endswith("balance_shioaji_cand2_tmfr1.json"))
        self.assertTrue(m0._get_rolling_cache_path().endswith("shioaji_MXFR1_cand0_latest.csv"))
        self.assertTrue(m2._get_rolling_cache_path().endswith("shioaji_TMFR1_cand2_latest.csv"))
        self.assertEqual(len({m0.balance_file, m1.balance_file, m2.balance_file}), 3)
        self.assertEqual(m2.point_value, 10.0)
        self.assertEqual(m2.commission, 10.0)

        with tempfile.TemporaryDirectory() as tmp:
            mon_tmf = _make_monitor(tmp, preset="cand2", mode="shioaji", contract_code="TMFR1")
            mon_tmf.api = MagicMock()
            mon_tmf.contract = SimpleNamespace(code="TMFR1", name="微台近月")
            # 2 lots TMF (+100 pts * 10 NTD * 2 = 2000), comm 10*2*2=40, tax round(30000*10*2*2e-5)=12 + round(30100*10*2*2e-5)=12 -> 1936
            pts, pnl = mon_tmf._calc_pnl(30000.0, 30100.0, "LONG", 2)
            self.assertEqual(pts, 100.0)
            self.assertEqual(pnl, 1936.0)

    def test_cross_contract_order_and_deal_callbacks_are_isolated(self):
        import shioaji as sj

        with tempfile.TemporaryDirectory() as tmp:
            mon_mxf = _make_monitor(tmp, preset="cand0", mode="shioaji", contract_code="MXFR1")
            mon_mxf.contract = SimpleNamespace(code="MXFI6", name="小台近月")
            mon_mxf.pending_entry_order = {
                "direction": "LONG",
                "entry_price": 30000.0,
                "sl": 29900.0,
                "sl2": 29890.0,
                "tp1": 30200.0,
                "tp2": 30300.0,
                "lots": 2,
                "signal_level": 2,
                "ordno": "mxf_ord_1",
            }
            # Cross-contract TMF FuturesDeal and Failed FuturesOrder MUST be ignored by MXF instance
            mon_mxf._on_order_callback(
                sj.OrderState.FuturesDeal,
                {"action": "Buy", "code": "TMFI6", "price": 30010.0, "quantity": 2, "ordno": "tmf_ord_9"},
            )
            mon_mxf._on_order_callback(
                sj.OrderState.FuturesOrder,
                {
                    "contract": {"code": "TMFI6"},
                    "status": {"status": "Failed"},
                    "order": {"id": "tmf_ord_9", "action": "Buy"},
                    "operation": {"op_code": "88", "op_msg": "other contract error"},
                },
            )
            self.assertIsNotNone(mon_mxf.pending_entry_order)
            self.assertIsNone(mon_mxf.active_position)

            # Matching MXFI6 FuturesDeal activates MXF position cleanly
            mon_mxf._on_order_callback(
                sj.OrderState.FuturesDeal,
                {"action": "Buy", "code": "MXFI6", "price": 30000.0, "quantity": 2, "ordno": "mxf_ord_1"},
            )
            self.assertIsNone(mon_mxf.pending_entry_order)
            self.assertIsNotNone(mon_mxf.active_position)
            self.assertEqual(mon_mxf.active_position["entry_filled_lots"], 2)


class TestAntiRepaintingCadenceAndSignalParity(unittest.TestCase):
    def test_live_monitor_analyzes_only_on_5m_close_while_checking_sl_every_tick(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_monitor(tmp, preset="cand1", mode="shioaji")
            mon.api = MagicMock()
            mon.contract = SimpleNamespace(code="MXFR1", name="小台近月")
            mon.api.Order.return_value = MagicMock()
            mon.api.place_order.return_value = SimpleNamespace(order=SimpleNamespace(id="ord1"))

            mon.active_position = {
                "direction": "LONG",
                "entry_price": 30000.0,
                "real_entry_price": 30000.0,
                "sl": 29900.0,
                "sl2": 29900.0,
                "sl1_hit": False,
                "tp1": 30200.0,
                "tp2": 30300.0,
                "stage": 1,
                "lots": 2,
                "entry_filled_lots": 2,
                "entry_fill_value": 60000.0,
            }

            with patch.object(mon, "_analyze_and_print_state") as analyze_mock:
                # Feed 09:00, 09:01, 09:02, 09:03, 09:04 -> still inside 09:00..09:04 5M bar -> NO analyze!
                for minute in range(0, 5):
                    mon._process_new_tick(30010.0 + minute, 5, datetime.datetime(2026, 9, 18, 9, minute, 10))
                analyze_mock.assert_not_called()

                # Mid-bar tick hits TP2 (30300) at 09:04:40 -> tick exit triggers immediately!
                mon._process_new_tick(30305.0, 3, datetime.datetime(2026, 9, 18, 9, 4, 40))
                self.assertIn("pending_close", mon.active_position)
                analyze_mock.assert_not_called()

                # Arrival of 09:05:02 closes the 09:00..09:04 5M bar -> analyze called EXACTLY ONCE!
                mon._process_new_tick(30302.0, 6, datetime.datetime(2026, 9, 18, 9, 5, 2))
                analyze_mock.assert_called_once()

    def test_1star_5m_sweep_triggers_reverse_and_session_end_blocks_new_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_monitor(tmp, preset="cand1", mode="mock")
            # Seed 10 1M bars
            base_dt = datetime.datetime(2026, 9, 18, 21, 20, 0)
            mon.history_1m = [
                {
                    "ts": base_dt + datetime.timedelta(minutes=i),
                    "open": 30000.0,
                    "high": 30010.0,
                    "low": 29990.0,
                    "close": 30000.0,
                    "volume": 100,
                }
                for i in range(10)
            ]
            # Open LONG position first
            mon._place_simulated_2stage_order(
                "LONG", 30000.0, 29850.0, 30300.0, signal_level=1, lots=2, sl2_price=29850.0, tp2_price=30450.0
            )
            self.assertEqual(mon.active_position["direction"], "LONG")

            # Opposing 1★ 5M Sweep High aligned with 30M BEARISH at 21:25..21:29 must reverse LONG -> SHORT!
            fake_ltf = pd.DataFrame([{
                "ts": pd.Timestamp("2026-09-18 21:25:00"),
                "last_1m_ts": pd.Timestamp("2026-09-18 21:29:00"),
                "open": 30000.0,
                "high": 30120.0,
                "low": 29990.0,
                "close": 30050.0,
                "trend_5m": "BEARISH",
                "is_volatile": True,
                "cisd_bullish": False,
                "cisd_bearish": False,
                "mss_bullish": False,
                "mss_bearish": False,
                "sweep_low": False,
                "sweep_high": True,
                "bullish_ob_low": np.nan,
                "bullish_ob_high": np.nan,
                "bearish_ob_low": 30080.0,
                "bearish_ob_high": 30150.0,
                "confirmed_sl_1m": np.nan,
                "confirmed_sh_1m": 30120.0,
                "leg_low_1m": np.nan,
                "leg_high_1m": 30150.0,
            }])
            with patch.object(mon.detector, "process_htf_structure", return_value=fake_ltf), patch.object(
                mon.detector, "process_ltf_signals", return_value=fake_ltf
            ):
                mon._analyze_and_print_state(trigger_actions=True)

            self.assertIsNotNone(mon.active_position)
            self.assertEqual(mon.active_position["direction"], "SHORT")
            self.assertEqual(mon.active_position["lots"], 2)

            # Session-closing 5M bar (last_1m_ts = 04:59) with opposing BULLISH Sweep closes SHORT without opening new LONG!
            fake_close_bar = fake_ltf.copy()
            fake_close_bar["ts"] = pd.Timestamp("2026-09-19 04:55:00")
            fake_close_bar["last_1m_ts"] = pd.Timestamp("2026-09-19 04:59:00")
            fake_close_bar["trend_5m"] = "BULLISH"
            fake_close_bar["sweep_high"] = False
            fake_close_bar["sweep_low"] = True
            with patch.object(mon.detector, "process_htf_structure", return_value=fake_close_bar), patch.object(
                mon.detector, "process_ltf_signals", return_value=fake_close_bar
            ):
                mon._analyze_and_print_state(trigger_actions=True)

            self.assertIsNone(mon.active_position)

    def test_broker_reconcile_uses_percentage_max_sl_and_order_reject_clears_ghost(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_monitor(tmp, preset="cand1", mode="shioaji")
            mon.contract = SimpleNamespace(code="MXFR1", name="小台近月")
            mon.api = MagicMock()
            mon.api.futopt_account = SimpleNamespace(account_id="fut1")
            mon.api.list_positions.return_value = [
                SimpleNamespace(code="MXFI6", direction="Buy", quantity=2, price=45000.0)
            ]
            mon._reconcile_broker_positions()
            self.assertIsNotNone(mon.active_position)
            # 0.80% of 45000 = 360 pts -> SL = 44640, TP = 45000 + 360*3 = 46080
            self.assertAlmostEqual(mon.active_position["sl"], 44640.0)
            self.assertAlmostEqual(mon.active_position["tp2"], 46080.0)

            # Reject on 0-fill initial order clears ghost position
            mon.active_position = {
                "direction": "LONG",
                "entry_price": 45000.0,
                "sl": 44640.0,
                "tp1": 45720.0,
                "tp2": 46080.0,
                "stage": 1,
                "lots": 2,
                "entry_filled_lots": 0,
            }
            mon._handle_order_status_event({
                "status": {"status": "Failed"},
                "order": {"id": "o1", "action": "Buy"},
                "operation": {"op_code": "88", "op_msg": "insufficient margin"},
            })
            self.assertIsNone(mon.active_position)

    def test_unclosed_30m_bar_is_excluded_at_0905_in_live_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_monitor(tmp, preset="cand1", mode="mock")
            # Build 12 closed 30M bars yesterday (flat/range so trend_5m == NONE),
            # then at 09:00..09:04 surge +500 pts inside an UNCLOSED 09:00..09:29 30M bar!
            bars = []
            t0 = datetime.datetime(2026, 6, 1, 15, 0)
            for m in range(14 * 60):  # 15:00 -> 04:59
                ts = t0 + datetime.timedelta(minutes=m)
                wave = 40.0 if ((m // 30) == 5) else 0.0
                bars.append({
                    "ts": pd.Timestamp(ts),
                    "open": 30000.0,
                    "high": 30020.0 + wave,
                    "low": 29980.0,
                    "close": 30000.0,
                    "volume": 200,
                })
            # Day 08:45..08:59 still below 30060 (closed 08:30 30M bar has close=30000 -> trend=NONE)
            for m in range(15):
                ts = datetime.datetime(2026, 6, 2, 8, 45) + datetime.timedelta(minutes=m)
                bars.append({
                    "ts": pd.Timestamp(ts),
                    "open": 30000.0,
                    "high": 30010.0,
                    "low": 29990.0,
                    "close": 30000.0,
                    "volume": 200,
                })
            # Day 09:00..09:04: huge surge to 30300 (if 09:00 30M bar leaked early at 09:05, trend would flip BULLISH!)
            for m in range(5):
                ts = datetime.datetime(2026, 6, 2, 9, 0) + datetime.timedelta(minutes=m)
                bars.append({
                    "ts": pd.Timestamp(ts),
                    "open": 30250.0,
                    "high": 30320.0,
                    "low": 30240.0,
                    "close": 30300.0,
                    "volume": 800,
                })
            mon.history_1m = bars
            captured_htf_lens = []
            orig_htf = mon.detector.process_htf_structure

            def spy_htf(df_h, **kw):
                captured_htf_lens.append((len(df_h), df_h["ts"].iloc[-1] if not df_h.empty else None))
                return orig_htf(df_h, **kw)

            with patch.object(mon.detector, "process_htf_structure", side_effect=spy_htf):
                mon._analyze_and_print_state(trigger_actions=False)

            self.assertEqual(len(captured_htf_lens), 1)
            # Last closed 30M bar at 09:05 must be the 08:30 bucket (closed at 09:00), NOT the unclosed 09:00 bucket!
            self.assertEqual(captured_htf_lens[0][1], pd.Timestamp("2026-06-02 08:30:00"))

    def test_session_open_resets_watchdog_and_prevents_spurious_reconnect_at_0845(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = _make_monitor(tmp, preset="cand2", mode="shioaji", contract_code="TMFR1")
            mon.last_tick_time = datetime.datetime(2026, 12, 3, 4, 59, 59)

            open_ts = datetime.datetime(2026, 12, 3, 8, 45, 0)
            mon._on_session_transition(open_ts, was_trading=False, is_trading=True)
            self.assertEqual(mon.last_tick_time, open_ts)

            # Verify _run_shioaji loop crossing 08:44:59 -> 08:45:00 does NOT trigger reconnect
            mon.last_tick_time = datetime.datetime(2026, 12, 3, 4, 59, 59)
            fake_times = iter([
                datetime.datetime(2026, 12, 3, 8, 44, 59),  # initial was_trading
                datetime.datetime(2026, 12, 3, 8, 45, 0),   # loop iter 1: transition to open!
                datetime.datetime(2026, 12, 3, 8, 45, 1),   # loop iter 2 -> exit via KeyboardInterrupt
            ])

            class FakeDateTime(datetime.datetime):
                @classmethod
                def now(cls, tz=None):
                    return next(fake_times)

            sleep_calls = {"n": 0}

            def fake_sleep(_sec):
                sleep_calls["n"] += 1
                if sleep_calls["n"] >= 2:
                    raise KeyboardInterrupt()

            reconnect_calls = []

            def fake_setup(is_reconnect=False):
                reconnect_calls.append(is_reconnect)

            with patch("smc_trader.monitor.datetime.datetime", FakeDateTime), patch(
                "smc_trader.monitor.time.sleep", side_effect=fake_sleep
            ), patch.object(mon, "_setup_shioaji_connection", side_effect=fake_setup):
                with self.assertRaises(KeyboardInterrupt):
                    mon._run_shioaji()

            # Only initial connect (is_reconnect=False); zero spurious reconnects at 08:45:00!
            self.assertEqual(reconnect_calls, [False])

    def test_balance_ledger_preserves_file_on_read_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bal_path = os.path.join(tmp, "bal_corrupt.json")
            with open(bal_path, "w", encoding="utf-8") as f:
                f.write("{corrupt-json")
            with patch.object(LiveMonitor, "_init_history", return_value=None):
                mon = LiveMonitor(
                    preset="cand1",
                    mode="mock",
                    balance_file=bal_path,
                    rolling_cache_file=os.path.join(tmp, "cache.csv"),
                )
            mon._update_balance(5000.0)
            with open(bal_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "{corrupt-json")


if __name__ == "__main__":
    unittest.main()
