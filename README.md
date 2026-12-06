# SMC Trading MTF (統一多週期：早盤 5M/1M ＋ 全天 24H 30M/5M)

統一整合原版早盤限價策略 (`cand0`) 與全天候 24H 市價雙候選 (`cand1` / `cand2`) 的單一程式碼庫，支援同機器**雙開小台 (`MXFR1`) ＋ 微台 (`TMFR1`)** 且於 Shioaji 同帳號內自動隔離委託回報、成交回報、對帳、餘額帳本、滾動快取與日誌。

## 策略 Preset 一鍵切換

| Preset | 週期 | 時段 / 委託 | 止損設定 | 停利架構 | 22 個月驗證基準（2 口） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`cand0`**（舊版早盤） | `5M` / `1M` | `09:00-11:00` / 限價 (`2★+`) | `two_stage`（固定 `20~110` 點） | `single`（`3.0R`） | **`MXFR1`: `+146,416 NTD`**（MDD `89,756` / `7.26%`，`PF 1.23`） |
| **`cand1`**（預設） | `30M` / `5M` | 全天 24H / 市價 (`1★+`) | `two_stage`（`0.15%~0.80%`） | `single`（`3.0R`） | `MXFR1`: `+934,325` / **`TMFR1`: `+172,918`**（零路徑誤差，WFE `116.1%`） |
| **`cand2`** | `30M` / `5M` | 全天 24H / 市價 (`1★+`) | `two_stage`（`0.15%~0.80%`） | `two_stage`（`2.0R` 保本 + `4.8R`） | `MXFR1`: `+1,126,724` / **`TMFR1`: `+210,090`**（MDD `101,870` / `8.7%`，WFE `58.3%`） |

> 手續費規則：`MXFR1` 自動套用小台預估 `20 NTD/邊`，`TMFR1` 自動套用微台預估 `10 NTD/邊`。

---

## 小台 (`MXFR1`) vs 微台 (`TMFR1`) 實測對照與配置建議

實測區間：`2025-02-04 ~ 2026-11-26`（共 `415,409` 根 1M K 棒，均含滑價／手續費／期交稅）：

| 策略 Preset | 用 `MXFR1`（小台 2 口） | 用 `TMFR1`（微台 2 口，10元/邊） | 改 `MXFR1` 1 口測試 | 5 折 WFE |
| :--- | :--- | :--- | :--- | :--- |
| **`cand0`**（早盤 5M/1M 限價） | **`+146,416 NTD`** / MDD **`89,756`** (`7.26%`, `PF 1.23`, 196 筆) | `+24,593 NTD` / MDD `18,284` (`PF 1.19`；若費率 20 元僅 `+16,753`) | `+25,784 NTD`（`PF 1.08`, WR 掉至 `31.19%`） | `13.88%` |
| **`cand1`**（全天 30M/5M 市價 `3.0R`） | `+934,325 NTD` / MDD `584,625` (`33.07%`, `PF 1.17`, 582 筆) | **`+172,918 NTD`** / MDD `119,371` (`10.29%`, `PF 1.16`) | `+461,627 NTD` / MDD `297,758` (`PF 1.17`) | **`116.1%`** |
| **`cand2`**（全天 30M/5M 市價 `2.0R/4.8R`） | `+1,126,724 NTD` / MDD `496,208` (`27.88%`, `PF 1.23`, 638 筆) | **`+210,090 NTD`** / MDD **`101,870`** (`8.70%`, `PF 1.21`) | `+602,193 NTD` / MDD `272,353` (`PF 1.22`) | **`58.3%`** |

> [!NOTE]
> `cand0` 在統一引擎跑出 `+146,416`（原專案為 `+125,325`），主因是統一引擎消除了舊版 `5M -> 1M` 對齊時多延遲 1 分鐘的微小時間差，讓 `09:05` 收線訊號即時生效。

### 強烈建議配置：`cand0` 跑小台 (`MXFR1`) ＋ `cand2`（或 `cand1`）跑微台 (`TMFR1`)

1. **回撤量級完全匹配一般帳戶風控**
   - `cand0` 單筆最大止損鎖死 `110` 點，跑 **2 口小台歷史 MDD 只有 `8.98 萬 NTD`**。
   - `cand1`/`cand2` 採 `0.15%~0.80%` 百分比止損加上跨夜／週末跳空風險（`45,000` 點時單筆停損可達 ~`360` 點），跑 2 口小台 MDD 高達 **`49.6 萬 ~ 58.5 萬 NTD`**；改放到 **2 口微台** 後，MDD 直接降為 **`10.2 萬 ~ 11.9 萬 NTD`**，兩套加起來回撤落在安全範圍。
2. **手續費損耗結構剛好相反**
   - `cand0` 平均停損與目標點數較小，若放在微台 2 口，固定手續費＋滑價（22 個月約 `2.9 萬 ~ 3.7 萬 NTD`）會吃掉超過一半毛利，十分不划算。
   - `cand2`/`cand1` 是 `30M/5M` 大波段（動輒抓 400～1,200 點以上行情），在微台 2 口仍保有 `PF 1.16 ~ 1.21` 與 `+17.3 萬 ~ +21.0 萬` 淨利，手續費稀釋極低。
3. **兩套策略結構上都需要「2 口」才能正常運作**
   - `cand0` 依賴 `SL1` 觸及先平一半（`two_stage` 止損），實測若縮成 1 口小台，無法分批減碼會導致 `PF` 從 `1.23` 崩跌至 `1.08`（僅剩 `+25,784`）；而 `cand2` 也要 2 口才能跑 `2.0R` 保本＋`4.8R` Runner。用「`cand0 × MXFR1(2口)` ＋ `cand2 × TMFR1(2口)`」可同時讓兩邊都完整發揮 2 口分批機制，不必自斷手腳。

> [!WARNING]
> **風險提醒**：雖然兩者回測歷史總損益皆為正（雙開組合 22 個月合計約 `+35.6 萬 NTD`），但 `cand0` 的樣本數較少（196 筆、`WFE 13.88%`），`cand2` 在 `TMFR1 2口` 下 1000 次 Bootstrap 95% CI 下緣仍略微跨零（`[-87.8, +751.9]`）。建議雙開前期仍維持 `.env` 的 `SHIOAJI_SIMULATION=true` 先走數週模擬實戰對帳與觀察。

---

## 快速啟動

### 1. 回測執行
```powershell
# 早盤限價舊版策略 cand0 (小台 2 口)
python run_backtest.py --preset cand0 --contract MXFR1 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv

# 預設全天市價策略 cand1 或 cand2 (微台 2 口)
python run_backtest.py --preset cand1 --contract TMFR1 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv
python run_backtest.py --preset cand2 --contract TMFR1 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv
```

### 2. 雙開執行指令（於 `D:\Antigravity\smc-trading-mtf` 開兩個終端機，同帳號分商品防沖銷）
```powershell
# 終端機 A：早盤 5M/1M 限價策略（小台 MXFR1 × 2 口）
python run_monitor.py --preset cand0 --contract MXFR1 --mode shioaji

# 終端機 B：全天 24H 30M/5M 市價策略（微台 TMFR1 × 2 口，也可換成 --preset cand1）
python run_monitor.py --preset cand2 --contract TMFR1 --mode shioaji
```

### 3. 執行自動化測試
```powershell
python -m unittest discover -s . -p "test_*.py" -v
```

### 4. 實盤（模擬）日誌 vs 同區間回測逐筆對帳
解析 `logs/` 中的實盤/模擬 log，對同期間快取 1M K 線重播 `Backtester`，比對訊號一致率與進場／SL／TP 實測不利滑價：
```powershell
python run_reconcile.py --log logs/monitor_20261203_shioaji_cand2.log --csv data_cache/shioaji_TMFR1_latest.csv --preset cand2 --contract TMFR1
# 選配匯出 Markdown 報告：
python run_reconcile.py --log logs/monitor_20261203_shioaji_cand2.log --preset cand2 --contract TMFR1 --output reports/reconcile_20261203.md
```

### 5. 成本與 K 棒路徑敏感度壓力測試 (`--stress-test`)
同時檢驗 `ohlc` 與保守 `reverse_ohlc` 在單邊滑價 `2 / 4 / 6 / 8 / 10` 點下的損益衰減與額外滑價損益兩平點：
```powershell
python run_backtest.py --preset cand2 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv --stress-test
```

### 6. 黃金基準等價驗證 (`tools/golden_snapshot.py`)
驗證 `cand0` / `cand1` / `cand2`（含 `MXFR1` / `TMFR1` 與 `ohlc` / `reverse_ohlc`）於 7 組情境的每筆平倉腿與淨損益完全等價：
```powershell
python tools/golden_snapshot.py --check golden/baseline.json
```
