from __future__ import annotations

import sys
import unittest
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smc_trader.data_provider import resample_timeframe
from smc_trader.smc_detector import SMCDetector
from smc_trader.stats_validator import StatsValidator


def _build_synthetic_trading_days(
    num_days: int = 45,
    start_date: str = "2024-01-02",
    seed: int = 42,
) -> pd.DataFrame:
    """Create consecutive TAIFEX-like business days (previous night 15:00-04:59 + day 08:45-13:44)."""
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range(start_date, periods=num_days)
    ts_chunks = []
    day_idx_chunks = []
    for i, d in enumerate(bdays):
        prev_cal_day = d - timedelta(days=3 if d.weekday() == 0 else 1)
        night = pd.date_range(f"{prev_cal_day.strftime('%Y-%m-%d')} 15:00:00", periods=840, freq="1min")
        day = pd.date_range(f"{d.strftime('%Y-%m-%d')} 08:45:00", periods=300, freq="1min")
        ts_chunks.append(night)
        ts_chunks.append(day)
        day_idx_chunks.append(np.full(len(night) + len(day), i, dtype=float))

    all_ts = np.concatenate([chunk.to_numpy() for chunk in ts_chunks])
    day_pos = np.concatenate(day_idx_chunks) + (np.arange(len(all_ts)) % 1140) / 1140.0
    n = len(all_ts)

    # Sharp multi-timeframe peaks, troughs, and decisive breakouts so 60M/120M/240M/1D
    # all confirm swings well inside swing_window=5 and break above/below htf_buffer cleanly.
    macro = np.select(
        [
            day_pos < 5.0,
            day_pos < 7.0,
            day_pos < 10.0,
            day_pos < 16.0,
            day_pos < 24.0,
            day_pos < 30.0,
        ],
        [
            100.0 * np.sin(np.pi * day_pos / 5.0),
            (day_pos - 5.0) * 200.0,                 # Spike to +400 around day 7
            400.0 - (day_pos - 7.0) * 220.0,         # Drop to -260 around day 10
            -260.0 + (day_pos - 10.0) * 80.0,        # Slow base recovery to +220 at day 16
            220.0 + (day_pos - 16.0) * 140.0,        # Decisive breakout rally to +1340 at day 24
            1340.0 - (day_pos - 24.0) * 90.0,        # Pullback across day 24..30
        ],
        default=800.0 + (day_pos - 30.0) * 70.0,     # Continuation rally through day 45
    )
    intraday = 35.0 * np.sin(2.0 * np.pi * day_pos * 1.5) + 12.0 * np.sin(2.0 * np.pi * day_pos * 6.0)
    noise = rng.normal(0.0, 1.0, size=n)
    base = 18000.0 + macro + intraday + noise

    opens = base
    closes = base + rng.normal(0.0, 2.0, size=n)
    spread = np.abs(rng.normal(3.0, 1.0, size=n)) + 1.0
    highs = np.maximum(opens, closes) + spread
    lows = np.minimum(opens, closes) - spread
    volumes = rng.integers(50, 500, size=n)

    return pd.DataFrame(
        {
            "ts": pd.to_datetime(all_ts),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


class TestHTFAudit(unittest.TestCase):
    def test_session_anchored_60m_and_1d_bars_and_bar_close_ts(self) -> None:
        df_1m = _build_synthetic_trading_days(num_days=2, start_date="2024-01-03", seed=7)

        r60 = resample_timeframe(df_1m, 60, include_last_1m_ts=True, session_anchored=True)
        # 2 trading days * (14 night bars + 5 day bars) = 38 bars
        self.assertEqual(len(r60), 38)

        day1_bars = r60[
            (r60["ts"] >= pd.Timestamp("2024-01-03 08:45:00"))
            & (r60["ts"] <= pd.Timestamp("2024-01-03 13:44:00"))
        ]
        self.assertEqual(
            day1_bars["ts"].dt.strftime("%H:%M:%S").tolist(),
            ["08:45:00", "09:45:00", "10:45:00", "11:45:00", "12:45:00"],
        )
        self.assertEqual(
            day1_bars["bar_close_ts"].dt.strftime("%H:%M:%S").tolist(),
            ["09:45:00", "10:45:00", "11:45:00", "12:45:00", "13:45:00"],
        )

        night1_bars = r60[
            (r60["ts"] >= pd.Timestamp("2024-01-02 15:00:00"))
            & (r60["ts"] <= pd.Timestamp("2024-01-03 04:59:00"))
        ]
        self.assertEqual(len(night1_bars), 14)
        self.assertEqual(night1_bars.iloc[0]["ts"], pd.Timestamp("2024-01-02 15:00:00"))
        self.assertEqual(night1_bars.iloc[-1]["ts"], pd.Timestamp("2024-01-03 04:00:00"))
        self.assertEqual(night1_bars.iloc[-1]["bar_close_ts"], pd.Timestamp("2024-01-03 05:00:00"))

        r1d = resample_timeframe(df_1m, 1440, include_last_1m_ts=True, session_anchored=True)
        self.assertEqual(len(r1d), 2)
        self.assertEqual(r1d.iloc[0]["ts"], pd.Timestamp("2024-01-02 15:00:00"))
        self.assertEqual(r1d.iloc[0]["last_1m_ts"], pd.Timestamp("2024-01-03 13:44:00"))
        self.assertEqual(r1d.iloc[0]["bar_close_ts"], pd.Timestamp("2024-01-03 13:45:00"))
        self.assertEqual(r1d.iloc[1]["bar_close_ts"], pd.Timestamp("2024-01-04 13:45:00"))

        # Check OHLCV aggregation matches Night+Day of trading day 1
        d1_mask = (df_1m["ts"] >= pd.Timestamp("2024-01-02 15:00:00")) & (
            df_1m["ts"] <= pd.Timestamp("2024-01-03 13:44:00")
        )
        d1_raw = df_1m[d1_mask]
        self.assertAlmostEqual(r1d.iloc[0]["open"], float(d1_raw.iloc[0]["open"]))
        self.assertAlmostEqual(r1d.iloc[0]["high"], float(d1_raw["high"].max()))
        self.assertAlmostEqual(r1d.iloc[0]["low"], float(d1_raw["low"].min()))
        self.assertAlmostEqual(r1d.iloc[0]["close"], float(d1_raw.iloc[-1]["close"]))
        self.assertEqual(int(r1d.iloc[0]["volume"]), int(d1_raw["volume"].sum()))

    def test_continuous_session_indicators_enables_60m_ltf_atr_ma(self) -> None:
        df_1m = _build_synthetic_trading_days(num_days=4, start_date="2024-01-02", seed=11)
        df_htf = resample_timeframe(df_1m, 240, session_anchored=True)
        df_ltf = resample_timeframe(df_1m, 60, session_anchored=True)

        det_off = SMCDetector(
            htf_minutes=240, ltf_minutes=60, continuous_session_indicators=False
        )
        hp_off = det_off.process_htf_structure(df_htf, htf_minutes=240)
        lp_off = det_off.process_ltf_signals(df_ltf, hp_off, htf_minutes=240, ltf_minutes=60)

        det_on = SMCDetector(
            htf_minutes=240, ltf_minutes=60, continuous_session_indicators=True
        )
        hp_on = det_on.process_htf_structure(df_htf, htf_minutes=240)
        lp_on = det_on.process_ltf_signals(df_ltf, hp_on, htf_minutes=240, ltf_minutes=60)

        # Day 3+ bars (skipping first 2 trading days)
        day3_date = sorted(df_ltf["ts"].dt.date.unique())[3]
        sub_off = lp_off[lp_off["ts"].dt.date == day3_date]
        sub_on = lp_on[lp_on["ts"].dt.date == day3_date]

        self.assertGreater(sub_off["atr_ma"].isna().sum(), 10)
        self.assertEqual(int(sub_on["atr_ma"].isna().sum()), 0)
        self.assertEqual(int(sub_on["atr"].isna().sum()), 0)

    def test_no_lookahead_and_1d_rollover_continuity_across_all_4_tf_pairs(self) -> None:
        df_1m = _build_synthetic_trading_days(num_days=45, start_date="2024-01-02", seed=99)

        # Cutoff mid-day on business day 39 (after 3rd Wednesday 2024-02-21) right at a 60M close (10:44:00)
        bdays = pd.bdate_range("2024-01-02", periods=45)
        cutoff = pd.Timestamp(f"{bdays[38].strftime('%Y-%m-%d')} 10:44:00")
        cutoff_midbar = pd.Timestamp(f"{bdays[38].strftime('%Y-%m-%d')} 10:20:00")

        for tag_cutoff in (cutoff, cutoff_midbar):
            df_mut = df_1m.copy()
            fut_mask = df_mut["ts"] > tag_cutoff
            for col in ("open", "high", "low", "close"):
                df_mut.loc[fut_mask, col] = df_mut.loc[fut_mask, col] + 5000.0

            for htf_min, ltf_min in [(60, 15), (120, 30), (240, 60), (1440, 60)]:
                with self.subTest(htf=htf_min, ltf=ltf_min, cutoff=str(tag_cutoff)):
                    det = SMCDetector(
                        htf_minutes=htf_min,
                        ltf_minutes=ltf_min,
                        htf_buffer_scale_mode="pct",
                        htf_buffer_min_pct=0.0004,
                        htf_buffer_max_pct=0.0050,
                        continuous_session_indicators=True,
                    )

                    htf_base = resample_timeframe(df_1m, htf_min, session_anchored=True)
                    ltf_base = resample_timeframe(df_1m, ltf_min, session_anchored=True)
                    hp_base = det.process_htf_structure(htf_base, htf_minutes=htf_min)
                    lp_base = det.process_ltf_signals(
                        ltf_base, hp_base, htf_minutes=htf_min, ltf_minutes=ltf_min
                    )
                    exec_base = det.build_1m_execution_frame(df_1m, lp_base, ltf_minutes=ltf_min)
                    self.assertGreater((exec_base["trend_5m"] != "NONE").sum(), 0)

                    htf_mut = resample_timeframe(df_mut, htf_min, session_anchored=True)
                    ltf_mut = resample_timeframe(df_mut, ltf_min, session_anchored=True)
                    hp_mut = det.process_htf_structure(htf_mut, htf_minutes=htf_min)
                    lp_mut = det.process_ltf_signals(
                        ltf_mut, hp_mut, htf_minutes=htf_min, ltf_minutes=ltf_min
                    )
                    exec_mut = det.build_1m_execution_frame(df_mut, lp_mut, ltf_minutes=ltf_min)

                    b_sub = exec_base[exec_base["ts"] <= tag_cutoff].reset_index(drop=True)
                    m_sub = exec_mut[exec_mut["ts"] <= tag_cutoff].reset_index(drop=True)
                    pd.testing.assert_frame_equal(b_sub, m_sub)

        # Specifically verify 1D settlement rollover (2024-02-21 is 3rd Wednesday) does NOT wipe trend
        det_1d = SMCDetector(
            htf_minutes=1440,
            ltf_minutes=60,
            htf_buffer_scale_mode="pct",
            htf_buffer_min_pct=0.0004,
            htf_buffer_max_pct=0.0050,
            continuous_session_indicators=True,
        )
        htf_1d = resample_timeframe(df_1m, 1440, session_anchored=True)
        hp_1d = det_1d.process_htf_structure(htf_1d, htf_minutes=1440)
        non_none = int((hp_1d["trend_5m"] != "NONE").sum())
        self.assertGreater(non_none, 5)
        roll_day = hp_1d[hp_1d["bar_close_ts"].dt.strftime("%Y-%m-%d") == "2024-02-21"]
        self.assertEqual(len(roll_day), 1)
        prev_idx = roll_day.index[0] - 1
        self.assertNotEqual(hp_1d.loc[prev_idx, "trend_5m"], "NONE")
        self.assertNotEqual(roll_day.iloc[0]["trend_5m"], "NONE")

    def test_unbiased_mcpt_and_block_bootstrap_ci(self) -> None:
        sv = StatsValidator()

        # 1) Zero-edge strategy: gross wins equal round-trip costs so every net PnL is ~0
        zero_net_trades = []
        for pid in range(1, 31):
            gross_pts = 12.0 if pid % 2 == 0 else -4.0  # alternating, average net = 0 when cost=4 pts
            # Wait: make net_pnl literally alternate +0.0 / 0.0 AND also test +1000 / -1000
            zero_net_trades.append(
                {
                    "position_id": pid,
                    "qty": 2,
                    "gross_points": gross_pts,
                    "pnl": 1000.0 if pid % 2 == 0 else -1000.0,
                }
            )
        mcpt_zero = sv.run_mcpt(zero_net_trades, num_permutations=500)
        self.assertFalse(mcpt_zero["passed"])
        self.assertGreaterEqual(mcpt_zero["p_value"], 0.4)
        self.assertAlmostEqual(mcpt_zero["t_stat_net"], 0.0, places=6)

        # Case where gross is positive (+800 cost), but cost equals gross -> net PnL = 0
        breakeven_after_cost = [
            {
                "position_id": pid,
                "qty": 2,
                "gross_points": 8.0,
                "pnl": 0.0,
            }
            for pid in range(1, 31)
        ]
        mcpt_be = sv.run_mcpt(breakeven_after_cost, num_permutations=500)
        self.assertFalse(mcpt_be["passed"])
        self.assertGreaterEqual(mcpt_be["p_value"], 0.4)

        # 2) Strong positive net edge
        pos_trades = []
        for pid in range(1, 41):
            # Two legs per parent position to verify grouping
            pnl_val = 4500.0 if pid % 3 != 0 else -1200.0
            pos_trades.append({"position_id": pid, "qty": 1, "gross_points": 50.0, "pnl": pnl_val * 0.4})
            pos_trades.append({"position_id": pid, "qty": 1, "gross_points": 50.0, "pnl": pnl_val * 0.6})

        mcpt_pos = sv.run_mcpt(pos_trades, num_permutations=500)
        self.assertTrue(mcpt_pos["passed"])
        self.assertLess(mcpt_pos["p_value"], 0.05)
        self.assertGreaterEqual(mcpt_pos["t_stat_net"], 2.0)

        # 3) Block-10 bootstrap preserves parent positions
        blk_pos = sv.run_block_bootstrap_ci(pos_trades, block_size=10, num_bootstrap=500)
        self.assertEqual(blk_pos["block_size"], 10)
        self.assertTrue(blk_pos["passed"])
        self.assertGreater(blk_pos["low_ci"], 0.0)
        self.assertLess(blk_pos["low_ci"], blk_pos["mean_pnl"])
        self.assertLess(blk_pos["mean_pnl"], blk_pos["high_ci"])

        blk_zero = sv.run_block_bootstrap_ci(zero_net_trades, block_size=10, num_bootstrap=500)
        self.assertFalse(blk_zero["passed"])
        self.assertLessEqual(blk_zero["low_ci"], 0.0)


if __name__ == "__main__":
    unittest.main()
