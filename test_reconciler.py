import datetime
import tempfile
import unittest

import pandas as pd

from smc_trader.reconciler import (
    parse_monitor_log_lines,
    reconcile_live_vs_backtest,
)


class TestReconciler(unittest.TestCase):
    def test_parse_cand2_tmfr1_log_and_partial_fills_and_legacy_format(self):
        sample_lines = [
            "2026-12-03 00:03:33 | INFO    | SMC Monitor Logger 啟動 | log file: x.log\n",
            "2026-12-03 00:03:33 | INFO    | SMC-MTF 監控系統啟動 | preset=cand2 (候選 2) | mode=shioaji | contract=TMFR1 (10 NTD/pt) | TF=30M/5M\n",
            "2026-12-03 00:03:45 | INFO    | 開始接收即時報價，按下 Ctrl+C 結束監控。\n",
            "2026-12-03 00:05:01 | INFO    | [00:04:00] 5M 收盤: 41157.0 | 大結構 (30M): BEARISH | Preset: cand2\n",
            "2026-12-03 00:05:01 | INFO    |        即時信號 : 無特殊信號\n",
            # Midnight wrap test: log date 12-03 00:00:01 with 23:59:00 bar -> bar_ts date should be 12-02
            "2026-12-03 00:00:01 | INFO    | [23:59:00] 5M 收盤: 41100.0 | 大結構 (30M): BEARISH | Preset: cand2\n",
            # Exact real 09:25 trade structure from monitor_20261203_shioaji_cand2.log
            "2026-12-03 09:25:00 | INFO    | [09:24:00] 5M 收盤: 41473.0 | 大結構 (30M): BEARISH | Preset: cand2\n",
            "2026-12-03 09:25:00 | INFO    |        即時信號 : ★ [流動性掠奪] 5M Sweep High 形成！(賣方防守)\n",
            "2026-12-03 09:25:00 | INFO    | 🤖 [TMFR1 市價下單觸發 | cand2] 發起 2 口 SHORT 委託 | 市價: 41468, SL: 41530, TP1: 41344\n",
            "2026-12-03 09:25:01 | INFO    | ⚡ [成交回報] Action: Sell, 價格: 41463.0, 口數: 2\n",
            "2026-12-03 09:25:37 | SIGNAL  | ✅ [Shioaji 平倉委託已送出] 等待成交回報... (原因: 🛑 觸及 SL1 停損價 (分批停損))\n",
            "2026-12-03 09:25:37 | INFO    | ⚡ [成交回報] Action: Buy, 價格: 41542.0, 口數: 1\n",
            "2026-12-03 09:25:37 | INFO    | 餘額更新: +0 -> -846 NTD (本次 -846)\n",
            "2026-12-03 09:25:37 | SIGNAL  | 平倉戰報 (分批停損 (SL1)): -846 NTD\n",
            "2026-12-03 09:26:07 | SIGNAL  | ✅ [Shioaji 平倉委託已送出] 等待成交回報... (原因: 🛑 觸及 SL2 停損價 (最終停損))\n",
            "2026-12-03 09:26:07 | INFO    | ⚡ [成交回報] Action: Buy, 價格: 41560.0, 口數: 1\n",
            "2026-12-03 09:26:07 | INFO    | 餘額更新: -846 -> -1,872 NTD (本次 -1,026)\n",
            "2026-12-03 09:26:07 | SIGNAL  | 平倉戰報 (最終): -1,872 NTD\n",
            # Legacy format + partial entry fills
            "2026-12-03 10:00:00 | INFO    | 🤖 [Shioaji 模擬下單觸發] 自動發起 2 口小台 LONG 委託 | 限價: 45096, SL: 45075, TP1: 45159\n",
            "2026-12-03 10:00:01 | INFO    | ⚡ [成交回報] Action: Buy, 價格: 45100.0, 口數: 1\n",
            "2026-12-03 10:00:02 | INFO    | ⚡ [成交回報] Action: Buy, 價格: 45102.0, 口數: 1\n",
            "2026-12-03 10:05:00 | SIGNAL  | ✅ [Shioaji 平倉委託已送出] 等待成交回報... (原因: 🛑 觸及 SL 停損價)\n",
            "2026-12-03 10:05:01 | INFO    | ⚡ [成交回報] Action: Sell, 價格: 45070.0, 口數: 2\n",
            "2026-12-03 10:05:01 | INFO    | 餘額更新: -1,872 -> -5,072 NTD (本次 -3,200)\n",
            "2026-12-03 10:05:01 | SIGNAL  | 平倉戰報 (停損出場): -3,200 NTD\n",
        ]

        parsed = parse_monitor_log_lines(sample_lines)
        self.assertEqual(parsed.preset, "cand2")
        self.assertEqual(parsed.contract_code, "TMFR1")
        self.assertEqual(parsed.signals[1].bar_ts, datetime.datetime(2026, 12, 2, 23, 59, 0))
        self.assertEqual(len(parsed.trades), 2)

        t1 = parsed.trades[0]
        self.assertEqual(t1.direction, "SHORT")
        self.assertEqual(t1.entry_ref_price, 41468.0)
        self.assertEqual(t1.entry_avg_price, 41463.0)
        self.assertAlmostEqual(t1.entry_slippage, 5.0)
        self.assertEqual(len(t1.legs), 2)
        self.assertEqual(t1.legs[0].stage_label, "SL1")
        self.assertEqual(t1.legs[0].reason, "🛑 觸及 SL1 停損價 (分批停損)")
        self.assertEqual(t1.legs[0].avg_fill_price, 41542.0)
        self.assertAlmostEqual(t1.legs[0].reported_pnl_ntd, -846.0)
        self.assertAlmostEqual(t1.legs[0].leg_pnl_ntd, -846.0)
        self.assertAlmostEqual(t1.legs[0].exit_slippage("SHORT"), 12.0)
        self.assertEqual(t1.legs[1].avg_fill_price, 41560.0)
        self.assertAlmostEqual(t1.legs[1].leg_pnl_ntd, -1026.0)
        self.assertAlmostEqual(t1.realized_pnl_ntd, -1872.0)

        t2 = parsed.trades[1]
        self.assertEqual(t2.direction, "LONG")
        self.assertAlmostEqual(t2.entry_avg_price, 45101.0)  # (45100 + 45102)/2
        self.assertAlmostEqual(t2.entry_slippage, 5.0)       # 45101 - 45096
        self.assertAlmostEqual(t2.legs[0].exit_slippage("LONG"), 5.0)  # 45075 - 45070
        self.assertAlmostEqual(t2.realized_pnl_ntd, -3200.0)

    def test_reconcile_live_vs_backtest_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Generate 4000 1M bars so 30M/5M pipeline can initialize cleanly
            n = 1200
            ts_list = [datetime.datetime(2026, 6, 1, 8, 45) + datetime.timedelta(minutes=i) for i in range(n)]
            df = pd.DataFrame({
                "ts": ts_list,
                "open": [30000.0] * n,
                "high": [30010.0] * n,
                "low": [29990.0] * n,
                "close": [30000.0] * n,
                "volume": [300] * n,
            })
            csv_path = f"{tmp}/sample.csv"
            log_path = f"{tmp}/sample.log"
            df.to_csv(csv_path, index=False)
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("2026-06-01 08:45:00 | INFO | SMC-MTF 監控系統啟動 | preset=cand2 | mode=shioaji | contract=TMFR1\n")
                f.write("2026-06-01 08:45:00 | INFO | 開始接收即時報價，按下 Ctrl+C 結束監控。\n")
                f.write("2026-06-01 10:00:00 | INFO | 🤖 [TMFR1 市價下單觸發 | cand2] 發起 2 口 SHORT 委託 | 市價: 30000, SL: 30050, TP1: 29900\n")
                f.write("2026-06-01 10:00:01 | INFO | ⚡ [成交回報] Action: Sell, 價格: 29998.0, 口數: 2\n")
                f.write("2026-06-01 10:05:00 | SIGNAL | ✅ [Shioaji 平倉委託已送出] 等待成交回報... (原因: 🛑 觸及 SL 停損價)\n")
                f.write("2026-06-01 10:05:01 | INFO | ⚡ [成交回報] Action: Buy, 價格: 30055.0, 口數: 2\n")
                f.write("2026-06-01 10:05:01 | SIGNAL | 平倉戰報 (最終): -1,204 NTD\n")

            res = reconcile_live_vs_backtest(log_path=log_path, csv_path=csv_path, preset="cand2", contract_code="TMFR1")
            self.assertEqual(len(res["live_only"]), 1)
            self.assertAlmostEqual(res["live_total_pnl"], -1204.0)
            self.assertEqual(res["entry_slippages"], [2.0])
            self.assertEqual(res["sl_exit_slippages"], [5.0])


if __name__ == "__main__":
    unittest.main()
