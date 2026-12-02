# SMC Trading MTF (30M/5M 全天 24H 市價單雙候選系統)

獨立於原 `smc-trading`（早盤 5M/1M 限價）的多週期全天候（日盤＋夜盤）市價單 SMC 交易系統。

## 策略 Preset 一鍵切換

| Preset | 週期 | 時段 / 委託 | 止損縮放 | 停利架構 | 22 個月驗證基準（2 口小台） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`cand1`**（預設） | `30M` / `5M` | 全天 24H / 市價 | `two_stage`（`0.15%~0.80%` 動態百分比） | **`single`（單段 `3.0R`）** | `+934,325 NTD`（`ohlc == reverse_ohlc`，零路徑誤差，WFE `116.1%`） |
| **`cand2`** | `30M` / `5M` | 全天 24H / 市價 | `two_stage`（`0.15%~0.80%` 動態百分比） | **`two_stage`（`2.0R` 保本 + `4.8R` Runner）** | `+1,126,724 NTD`（`rev_ohlc +901,431`，多空／日夜均衡，MDD `27.88%`） |

## 快速啟動

### 1. 回測執行
```powershell
# 預設執行 cand1 (30M/5M 單段 3.0R) 並使用本地 CSV
python run_backtest.py --preset cand1 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv

# 切換執行 cand2 (30M/5M 兩段 2.0R/4.8R)
python run_backtest.py --preset cand2 --csv data_cache/shioaji_TXFR1_2025-01-01_2026-11-26.csv

# Mock 模式含統計檢定 (MCPT / Bootstrap / Walk-Forward)
python run_backtest.py --preset cand1 --mode mock --start 2026-06-01 --end 2026-06-30 --validate
```

### 2. 即時監控與模擬／實盤下單
```powershell
# 本地加速模擬監控
python run_monitor.py --preset cand1 --mode mock

# Shioaji 即時行情訂閱（請先確認 .env 中 SHIOAJI_SIMULATION=true）
python run_monitor.py --preset cand1 --mode shioaji
python run_monitor.py --preset cand2 --mode shioaji

# 降低回檔風險：改下 1 口小台，或切換微台 TMFR1 (10 NTD/點)
python run_monitor.py --preset cand1 --mode shioaji --lots 1
python run_monitor.py --preset cand2 --mode shioaji --contract TMFR1 --lots 2
```

### 3. 執行自動化測試
```powershell
python -m unittest discover -s . -p "test_*.py" -v
```
