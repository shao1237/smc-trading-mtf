import unittest

import numpy as np
import pandas as pd

from smc_trader.backtester import Backtester
from smc_trader.data_provider import MockDataProvider
from smc_trader.reporter import Reporter
from smc_trader.stats_validator import StatsValidator


def make_signal_df():
    ts = pd.date_range("2026-06-02 21:25:00", periods=6, freq="min")
    return pd.DataFrame({
        "ts": ts,
        "open": [30000.0, 30000.0, 30100.0, 30250.0, 30350.0, 30400.0],
        "high": [30010.0, 30150.0, 30320.0, 30420.0, 30450.0, 30450.0],
        "low": [29990.0, 29995.0, 30080.0, 30200.0, 30300.0, 30350.0],
        "close": [30000.0, 30120.0, 30280.0, 30380.0, 30400.0, 30420.0],
        "volume": [200] * 6,
        "trend_5m": ["BULLISH"] + ["NONE"] * 5,
        "is_volatile": [True] + [False] * 5,
        "sweep_low": [True] + [False] * 5,
        "sweep_high": [False] * 6,
        "mss_bullish": [False] * 6,
        "mss_bearish": [False] * 6,
        "cisd_bullish": [False] * 6,
        "cisd_bearish": [False] * 6,
        "bullish_ob_low": [29900.0] + [np.nan] * 5,  # dist = 100 pts (between 0.15%=45 and 0.80%=240)
        "bullish_ob_high": [29950.0] + [np.nan] * 5,
        "leg_low_1m": [29880.0] + [np.nan] * 5,
        "confirmed_sl_1m": [29900.0] + [np.nan] * 5,
        "bearish_ob_high": [np.nan] * 6,
        "bearish_ob_low": [np.nan] * 6,
        "leg_high_1m": [np.nan] * 6,
        "confirmed_sh_1m": [np.nan] * 6,
        "ref_close_ltf": [30000.0] + [np.nan] * 5,
    })


class TestMTFBacktester(unittest.TestCase):
    def test_cand1_vs_cand2_defaults_and_switching(self):
        bt0 = Backtester(preset="cand0")
        self.assertEqual(bt0.preset, "cand0")
        self.assertEqual((bt0.htf_minutes, bt0.ltf_minutes), (5, 1))
        self.assertTrue(bt0.time_filter)
        self.assertEqual(bt0.entry_mode, "limit")
        self.assertEqual(bt0.min_signal_level, 2)
        self.assertEqual((bt0.sl_scale_mode, bt0.min_sl_points, bt0.max_sl_points), ("points", 20.0, 110.0))
        self.assertEqual((bt0.tp_mode, bt0.default_rr), ("single", 3.0))

        bt1 = Backtester()  # default cand1
        self.assertEqual(bt1.preset, "cand1")
        self.assertEqual((bt1.htf_minutes, bt1.ltf_minutes), (30, 5))
        self.assertFalse(bt1.time_filter)
        self.assertEqual(bt1.entry_mode, "market")
        self.assertEqual(bt1.min_signal_level, 1)
        self.assertEqual(bt1.sl_mode, "two_stage")
        self.assertEqual(bt1.tp_mode, "single")
        self.assertEqual(bt1.default_rr, 3.0)
        self.assertEqual(bt1.sl_scale_mode, "pct")
        self.assertEqual((bt1.min_sl_pct, bt1.max_sl_pct), (0.0015, 0.0080))

        bt2 = Backtester(preset="cand2")
        self.assertEqual(bt2.preset, "cand2")
        self.assertEqual(bt2.tp_mode, "two_stage")
        self.assertEqual((bt2.tp1_rr, bt2.default_rr), (2.0, 4.8))

    def test_cand1_single_3r_hits_tp_full_with_zero_path_divergence(self):
        df = make_signal_df()
        # Entry at bar 1 open = 30000, dist1 = 100 -> TP = 30300 (reached at bar 2 high=30320!)
        bt_o = Backtester(preset="cand1", intrabar_path="ohlc")
        bt_r = Backtester(preset="cand1", intrabar_path="reverse_ohlc")
        tr_o, _ = bt_o.run(df)
        tr_r, _ = bt_r.run(df)
        self.assertEqual(len(tr_o), 1)
        self.assertEqual(tr_o[0]["exit_type"], "TP_Full")
        self.assertEqual(tr_o[0]["exit_price"], 30300.0)
        self.assertEqual(tr_o[0]["qty"], 2)
        self.assertEqual(tr_o[0]["pnl"], tr_r[0]["pnl"])

    def test_cand2_two_stage_hits_tp1_then_eod_or_runner_rev(self):
        df = make_signal_df()
        # Entry 30000, dist1 = 100 -> TP1 = 30200 (reached on bar 2 high=30320), runner held to EOD 30420
        bt2 = Backtester(preset="cand2")
        tr2, _ = bt2.run(df)
        self.assertEqual([(t["exit_type"], t["qty"]) for t in tr2], [("TP1", 1), ("EOD", 1)])
        self.assertEqual(tr2[0]["position_id"], tr2[1]["position_id"])

    def test_single_lot_risk_halving_mode_exits_cleanly(self):
        df = make_signal_df()
        bt_1lot = Backtester(preset="cand2", order_lots=1)
        tr, _ = bt_1lot.run(df)
        self.assertEqual([(t["exit_type"], t["qty"]) for t in tr], [("TP_Full", 1)])

    def test_walk_forward_and_mcpt_and_reporter_on_mtf_mock_data(self):
        df_1m = MockDataProvider(seed=11, include_night=True).get_1m_data("2026-06-01", "2026-06-12")
        sv = StatsValidator()
        wfa = sv.run_walk_forward(df_1m, num_folds=2, backtester_kwargs={"preset": "cand1"})
        self.assertIn("folds", wfa)
        self.assertGreater(len(wfa["folds"]), 0)

        wfa0 = sv.run_walk_forward(df_1m, num_folds=2, backtester_kwargs={"preset": "cand0"})
        self.assertIn("folds", wfa0)
        self.assertGreater(len(wfa0["folds"]), 0)

        bt = Backtester(preset="cand2")
        tr, _ = bt.run(make_signal_df())
        mcpt = sv.run_mcpt(tr, num_permutations=20)
        boot = sv.run_bootstrap_ci(tr, num_bootstrap=50)
        self.assertAlmostEqual(mcpt["real_profit"], round(sum(t["pnl"] for t in tr), 1))
        self.assertAlmostEqual(boot["mean_pnl"], round(sum(t["pnl"] for t in tr), 1))

        rep = Reporter(output_dir="reports")
        eq = [{"ts": pd.Timestamp("2026-06-02 21:25"), "equity": 1000000.0, "balance": 1000000.0}]
        for t in tr:
            eq.append({"ts": t["exit_time"], "equity": t["balance_after"], "balance": t["balance_after"]})
        m = rep.calculate_metrics(tr, eq, 1000000.0)
        self.assertEqual(m["total_trades"], 1)


if __name__ == "__main__":
    unittest.main()
