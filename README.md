# SMC Trading MTF (統一多週期：早盤 5M/1M ＋ 全天 24H 30M/5M)

統一整合原版早盤限價策略 (`cand0`) 與全天候 24H 市價雙候選 (`cand1` / `cand2`) 的單一程式碼庫，支援同機器**雙開小台 (`MXFR1`) ＋ 微台 (`TMFR1`)** 且於 Shioaji 同帳號內自動隔離委託回報、成交回報、對帳、餘額帳本、滾動快取與日誌。

## 策略 Preset 一鍵切換

| Preset | 週期 | 時段 / 委託 | 止損設定 | 停利架構 | 22 個月驗證基準（2 口） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`cand0`**（舊版早盤） | `5M` / `1M` | `09:00-11:00` / 限價 (`2★+`) | `two_stage`（固定 `20~110` 點） | `single`（`3.0R`） | **`MXFR1`: `+146,416 NTD`**（MDD `89,756` / `7.26%`，`PF 1.23`） |
| **`cand1`**（預設） | `30M` / `5M` | 全天 24H / 市價 (`1★+`) | `two_stage`（`0.15%~0.80%`） | `single`（`3.0R`） | `MXFR1`: `+934,325` / **`TMFR1`: `+172,918`**（零路徑誤差，WFE `116.1%`） |
| **`cand2`** | `30M` / `5M` | 全天 24H / 市價 (`1★+`) | `two_stage`（`0.15%~0.80%`） | `two_stage`（`2.0R` 保本 + `4.8R`） | `MXFR1`: `+1,126,724` / **`TMFR1`: `+210,090`**（MDD `101,870` / `8.7%`，WFE `58.3%`） |

> 手續費規則：`MXFR1` 自動套用小台預估 `20 NTD/邊`，`TMFR1` 自動套用微台預估 `10 NTD/邊`。

## 快速啟動

### 1. 回測執行
```powershell
# 早盤限價舊版策略 cand0 (小台 2 口)
python run_backtest.py --preset cand0 --contract MXFR1 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv

# 預設全天市價策略 cand1 或 cand2 (微台 2 口)
python run_backtest.py --preset cand1 --contract TMFR1 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv
python run_backtest.py --preset cand2 --contract TMFR1 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv
```

### 2. 雙終端機同時獨立運行（Shioaji 同帳號建議分商品防沖銷）
```powershell
# 終端機 A：早盤 5M/1M 限價跑小台 (2 口 MXFR1)
python run_monitor.py --preset cand0 --contract MXFR1 --mode shioaji

# 終端機 B：全天 24H 30M/5M 市價跑微台 (2 口 TMFR1)
python run_monitor.py --preset cand2 --contract TMFR1 --mode shioaji
```

### 3. 執行自動化測試
```powershell
python -m unittest discover -s . -p "test_*.py" -v
```
