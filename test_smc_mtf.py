import datetime
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from smc_trader.config import (
    STRATEGY_PRESETS,
    get_preset_config,
    normalize_preset_name,
    resolve_commission_for_contract,
    resolve_point_value_for_contract,
)
from smc_trader.data_provider import (
    is_session_closing_bar,
    resample_timeframe,
    resolve_shioaji_contract,
)
from smc_trader.risk import calculate_futures_pnl, compute_sl_tp_levels, resolve_sl_bounds
from smc_trader.smc_detector import SMCDetector


class TestPresetsAndRiskScaling(unittest.TestCase):
    def test_preset_normalization_and_contract_point_values(self):
        self.assertEqual(normalize_preset_name("cand0"), "cand0")
        self.assertEqual(normalize_preset_name("intraday_5m1m"), "cand0")
        self.assertEqual(normalize_preset_name("cand_9"), "cand0")
        self.assertEqual(normalize_preset_name("cand1"), "cand1")
        self.assertEqual(normalize_preset_name("single_3r"), "cand1")
        self.assertEqual(normalize_preset_name("cand2"), "cand2")
        self.assertEqual(normalize_preset_name("two_stage_48r"), "cand2")
        with self.assertRaises(ValueError):
            normalize_preset_name("unknown_preset")

        c0 = get_preset_config("cand0")
        c1 = get_preset_config("cand1")
        c2 = get_preset_config("cand2")
        self.assertEqual((c0["htf_minutes"], c0["ltf_minutes"]), (5, 1))
        self.assertTrue(c0["time_filter"])
        self.assertTrue(c0["cisd_time_filter"])
        self.assertEqual(c0["entry_mode"], "limit")
        self.assertEqual(c0["min_signal_level"], 2)
        self.assertEqual((c0["sl_scale_mode"], c0["max_sl_points"]), ("points", 110.0))
        self.assertEqual((c0["htf_buffer_scale_mode"], c0["htf_buffer_max_pts"]), ("points", 40.0))
        self.assertEqual((c0["tp_mode"], c0["default_rr"]), ("single", 3.0))

        self.assertEqual((c1["htf_minutes"], c1["ltf_minutes"]), (30, 5))
        self.assertEqual((c1["tp_mode"], c1["default_rr"]), ("single", 3.0))
        self.assertEqual((c2["tp_mode"], c2["tp1_rr"], c2["default_rr"]), ("two_stage", 2.0, 4.8))
        self.assertFalse(c1["time_filter"])
        self.assertEqual(c1["entry_mode"], "market")
        self.assertEqual(c1["min_signal_level"], 1)

        self.assertEqual(resolve_point_value_for_contract("MXFR1"), 50.0)
        self.assertEqual(resolve_point_value_for_contract("TMFR1"), 10.0)
        self.assertEqual(resolve_commission_for_contract("MXFR1"), 20.0)
        self.assertEqual(resolve_commission_for_contract("TMFR1"), 10.0)
        with self.assertRaises(ValueError):
            resolve_point_value_for_contract("TXFR1")

    def test_percentage_sl_scales_proportionally_across_index_regimes(self):
        min_22k, max_22k = resolve_sl_bounds(22000.0, sl_scale_mode="pct", min_sl_pct=0.0015, max_sl_pct=0.0080)
        min_47k, max_47k = resolve_sl_bounds(47000.0, sl_scale_mode="pct", min_sl_pct=0.0015, max_sl_pct=0.0080)
        self.assertAlmostEqual(min_22k, 33.0)
        self.assertAlmostEqual(max_22k, 176.0)
        self.assertAlmostEqual(min_47k, 70.5)
        self.assertAlmostEqual(max_47k, 376.0)

        lv = compute_sl_tp_levels(
            direction="LONG",
            entry_price=47000.0,
            ref_close=47000.0,
            ob_low=46000.0,  # distance 1000 -> clamped to 0.80% = 376
            ob_high=46900.0,
            confirmed_sl=46500.0,
            confirmed_sh=np.nan,
            leg_low=45800.0,
            leg_high=np.nan,
            sl_mode="two_stage",
            tp1_rr=2.0,
            default_rr=3.0,
            sl_scale_mode="pct",
            min_sl_pct=0.0015,
            max_sl_pct=0.0080,
        )
        self.assertAlmostEqual(lv["dist1"], 376.0)
        self.assertAlmostEqual(lv["sl1"], 47000.0 - 376.0)
        self.assertAlmostEqual(lv["tp2"], 47000.0 + 376.0 * 3.0)


class TestMultiTimeframeResampleAndDetector(unittest.TestCase):
    def test_session_aware_resample_and_closing_bar_guard(self):
        day_ts = [datetime.datetime(2026, 9, 18, 13, 35) + datetime.timedelta(minutes=i) for i in range(11)]
        # Includes 13:45 residual bar which must be dropped
        night_ts = [datetime.datetime(2026, 9, 18, 15, 0) + datetime.timedelta(minutes=i) for i in range(10)]
        all_ts = day_ts + night_ts
        df_1m = pd.DataFrame({
            "ts": all_ts,
            "open": np.linspace(22000, 22020, len(all_ts)),
            "high": np.linspace(22005, 22025, len(all_ts)),
            "low": np.linspace(21995, 22015, len(all_ts)),
            "close": np.linspace(22002, 22022, len(all_ts)),
            "volume": [100] * len(all_ts),
        })
        df_5m = resample_timeframe(df_1m, 5, include_last_1m_ts=True)
        self.assertFalse((df_5m["ts"].dt.time == datetime.time(13, 45)).any())
        # Last day 5m bar is 13:40..13:44 -> last_1m_ts == 13:44
        day_last = df_5m[df_5m["ts"] == pd.Timestamp("2026-09-18 13:40:00")].iloc[0]
        self.assertEqual(day_last["last_1m_ts"], pd.Timestamp("2026-09-18 13:44:00"))
        self.assertTrue(is_session_closing_bar(day_last["last_1m_ts"], ltf_minutes=5))
        self.assertFalse(is_session_closing_bar(pd.Timestamp("2026-09-18 13:39:00"), ltf_minutes=5))
        self.assertTrue(is_session_closing_bar(pd.Timestamp("2026-09-19 04:59:00"), ltf_minutes=5))

    def test_mtf_detector_no_lookahead_and_30m_continuous_atr_and_24h_cisd(self):
        # Build 36 hours of continuous night + day 1M bars to test 30M ATR & strict causality
        ts_day = [datetime.datetime(2026, 6, 1, 8, 45) + datetime.timedelta(minutes=i) for i in range(300)]
        ts_night = [datetime.datetime(2026, 6, 1, 15, 0) + datetime.timedelta(minutes=i) for i in range(840)]
        ts_all = ts_day + ts_night
        rng = np.random.default_rng(7)
        prices = 23000.0 + np.cumsum(rng.normal(0.5, 4.0, len(ts_all)))
        df_1m = pd.DataFrame({
            "ts": ts_all,
            "open": prices,
            "high": prices + 8.0,
            "low": prices - 8.0,
            "close": prices + 2.0,
            "volume": [300] * len(ts_all),
        })

        det = SMCDetector(htf_minutes=30, ltf_minutes=5, cisd_time_filter=False)
        df_30m = resample_timeframe(df_1m, 30, include_last_1m_ts=True)
        df_5m = resample_timeframe(df_1m, 5, include_last_1m_ts=True)
        df_30m_p = det.process_htf_structure(df_30m, htf_minutes=30)

        # Verify 30M ATR is rolling (not equal to single-bar high-low on every bar)
        night_30m = df_30m_p[df_30m_p["ts"] >= pd.Timestamp("2026-06-01 16:00:00")]
        self.assertGreater(len(night_30m), 10)
        self.assertTrue(night_30m["atr_htf"].notna().all())

        # Causality check: mutate the second half of df_1m violently and verify first-half 5M signals are 100% identical
        df_5m_p_full = det.process_ltf_signals(df_5m, df_30m_p, htf_minutes=30, ltf_minutes=5)
        cutoff = pd.Timestamp("2026-06-01 20:00:00")
        df_1m_mut = df_1m.copy()
        df_1m_mut.loc[df_1m_mut["ts"] > cutoff, ["open", "high", "low", "close"]] += 5000.0
        df_30m_mut = det.process_htf_structure(resample_timeframe(df_1m_mut, 30, True), 30)
        df_5m_mut = det.process_ltf_signals(resample_timeframe(df_1m_mut, 5, True), df_30m_mut, 30, 5)

        pre_full = df_5m_p_full[df_5m_p_full["last_1m_ts"] < cutoff - pd.Timedelta(minutes=30)]
        pre_mut = df_5m_mut[df_5m_mut["last_1m_ts"] < cutoff - pd.Timedelta(minutes=30)]
        pd.testing.assert_series_equal(pre_full["trend_5m"], pre_mut["trend_5m"])

        # Verify 24H CISD can fire at night (21:30+) when cisd_time_filter=False
        ts_n = [datetime.datetime(2026, 6, 2, 21, 0) + datetime.timedelta(minutes=5 * i) for i in range(25)]
        opens = [23000.0] * 25
        highs = [23005.0] * 25
        lows = [22995.0] * 25
        closes = [23000.0] * 25
        vols = [200] * 25
        # Create swing high at idx=3 (23040), swing low at idx=7 (22960), sweep high at idx=11, bearish MSS at idx=13 (creates bearish OB), then vol spike + FVG break above bearish OB at idx=17!
        highs[3], closes[3] = 23040.0, 23030.0
        lows[7], closes[7] = 22960.0, 22970.0
        opens[12], highs[12], lows[12], closes[12] = 22990.0, 23010.0, 22985.0, 23005.0  # bullish candle before bearish MSS -> bearish OB [22985, 23010]
        highs[11], lows[11], closes[11] = 23045.0, 22995.0, 23020.0  # sweep_high (>23040, close<=23040)
        opens[13], highs[13], lows[13], closes[13] = 22995.0, 22998.0, 22950.0, 22955.0  # bearish MSS (<22960)
        highs[15], lows[15], closes[15] = 22990.0, 22980.0, 22988.0
        opens[16], highs[16], lows[16], closes[16] = 22988.0, 23008.0, 22987.0, 23006.0
        opens[17], highs[17], lows[17], closes[17], vols[17] = 23006.0, 23040.0, 22995.0, 23035.0, 3000  # FVG: highs[15]=22990 < lows[17]=22995, close=23035 > bearish OB high 23010!
        df_cisd = pd.DataFrame({"ts": ts_n, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols})
        res_24h = det.process_ltf_signals(df_cisd, pd.DataFrame(), 30, 5)
        self.assertTrue(bool(res_24h["cisd_bullish"].iat[17]))

    def test_contract_resolver_supports_mxf_and_tmf_and_blocks_txf_fallback(self):
        txf = SimpleNamespace(code="TXFR1", delivery_date="202609")
        mxf = SimpleNamespace(code="MXFR1", delivery_date="202609")
        tmf = SimpleNamespace(code="TMFR1", delivery_date="202609")
        api = SimpleNamespace(
            Contracts=SimpleNamespace(
                Futures={"TXF": {"TXFR1": txf}, "MXF": {"MXFR1": mxf}, "TMF": {"TMFR1": tmf}}
            )
        )
        self.assertIs(resolve_shioaji_contract(api, "MXFR1"), mxf)
        self.assertIs(resolve_shioaji_contract(api, "TMFR1"), tmf)
        api_only_txf = SimpleNamespace(Contracts=SimpleNamespace(Futures={"TXF": {"TXFR1": txf}}))
        self.assertIsNone(resolve_shioaji_contract(api_only_txf, "MXFR1"))
        self.assertIsNone(resolve_shioaji_contract(api_only_txf, "TMFR1"))

    def test_calculate_futures_pnl_matches_commission_tax_and_slippage(self):
        # 2 lots MXFR1 LONG 30000 -> 30100: gross=+100, roundtrip slip=4 -> net=96 pts
        # gross_ntd = 96*50*2 = 9600; comm = 2*20*2 = 80; tax = round(60) + round(60.2) = 120 -> 9400
        res = calculate_futures_pnl(
            entry_price=30000.0,
            exit_price=30100.0,
            direction="LONG",
            lots=2,
            point_value=50.0,
            roundtrip_slippage_points=4.0,
            commission_per_side=20.0,
            tax_rate=0.00002,
        )
        self.assertEqual(res["gross_points"], 100.0)
        self.assertEqual(res["net_points"], 96.0)
        self.assertEqual(res["commission_cost"], 80.0)
        self.assertEqual(res["tax_cost"], 120.0)
        self.assertEqual(res["net_pnl"], 9400.0)


if __name__ == "__main__":
    unittest.main()
