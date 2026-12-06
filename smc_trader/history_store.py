import datetime
import glob
import os
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from smc_trader.data_provider import normalize_1m_timestamps
from smc_trader.logger import get_logger

# 6000 根 1M K 棒 ≈ 200 根 30M K 棒（約 5 個完整日夜交易日），確保 30M Swing 與 ATR 暖機充足
MAX_HISTORY_BARS = 6000

logger = get_logger()


def is_txf_trading_time(dt: Optional[datetime.datetime] = None) -> bool:
    """判斷是否處於台指期日盤（08:45–13:45）或夜盤（15:00–05:00）交易時段。"""
    if dt is None:
        dt = datetime.datetime.now()
    weekday = dt.weekday()
    hm = (dt.hour, dt.minute)
    if weekday == 6:
        return False
    if weekday == 5:
        return hm < (5, 0)
    if weekday == 0:
        return ((8, 45) <= hm < (13, 45)) or (hm >= (15, 0))
    return (hm < (5, 0)) or ((8, 45) <= hm < (13, 45)) or (hm >= (15, 0))


def is_off_hours(dt: datetime.datetime) -> bool:
    """判斷時間是否落於台指期盤間休市時段（13:45–15:00 或 05:00–08:45）。"""
    t = dt.time()
    return (datetime.time(13, 45) <= t < datetime.time(15, 0)) or (
        datetime.time(5, 0) <= t < datetime.time(8, 45)
    )


class HistoryStore:
    """管理 1M K 線滾動記憶區、未收盤 K 棒聚合、原子快取讀寫與 Shioaji 缺口回補。"""

    def __init__(
        self,
        contract_code: str,
        preset: str,
        mode: str,
        htf_minutes: int,
        ltf_minutes: int,
        rolling_cache_file: Optional[str] = None,
        lock: Optional[threading.RLock] = None,
        max_history_bars: int = MAX_HISTORY_BARS,
    ):
        self.contract_code = contract_code
        self.preset = preset
        self.mode = mode
        self.htf_minutes = int(htf_minutes)
        self.ltf_minutes = int(ltf_minutes)
        self.rolling_cache_file = rolling_cache_file
        self._lock = lock or threading.RLock()
        self.max_history_bars = int(max_history_bars)
        self.history_1m: List[Dict[str, Any]] = []
        self.current_bar_1m: Optional[Dict[str, Any]] = None

    def get_rolling_cache_path(self) -> str:
        if self.rolling_cache_file is not None:
            return self.rolling_cache_file
        from smc_trader.config import DATA_CACHE_DIR

        return os.path.join(
            DATA_CACHE_DIR, f"shioaji_{self.contract_code}_{self.preset}_latest.csv"
        )

    def resolve_cache_candidate(self) -> Optional[str]:
        from smc_trader.config import DATA_CACHE_DIR

        rolling_cache = self.get_rolling_cache_path()
        contract_latest = os.path.join(DATA_CACHE_DIR, f"shioaji_{self.contract_code}_latest.csv")
        legacy_latest = os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_latest.csv")

        if self.mode == "shioaji":
            if os.path.exists(rolling_cache):
                return rolling_cache
            if os.path.exists(contract_latest):
                return contract_latest
            if os.path.exists(legacy_latest):
                return legacy_latest
            cache_files = glob.glob(
                os.path.join(DATA_CACHE_DIR, f"shioaji_{self.contract_code}_*.csv")
            )
            if not cache_files:
                cache_files = glob.glob(os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_*.csv"))
            return max(cache_files, key=os.path.getmtime) if cache_files else None

        if os.path.exists(rolling_cache):
            return rolling_cache
        if os.path.exists(contract_latest):
            return contract_latest
        if os.path.exists(legacy_latest):
            return legacy_latest
        return None

    def init_history(self, backfill_fn: Optional[Callable[[], None]] = None) -> None:
        logger.info(
            f"正在載入初始歷史數據，建立 {self.htf_minutes}M/{self.ltf_minutes}M 多週期結構基礎..."
        )
        latest_cache = self.resolve_cache_candidate()
        if latest_cache:
            try:
                df_cache = pd.read_csv(latest_cache)
                df_cache = normalize_1m_timestamps(df_cache)
                df_init = df_cache.tail(self.max_history_bars).copy()
                with self._lock:
                    self.history_1m = [
                        {
                            "ts": pd.to_datetime(r["ts"]).to_pydatetime().replace(tzinfo=None),
                            "open": float(r["open"]),
                            "high": float(r["high"]),
                            "low": float(r["low"]),
                            "close": float(r["close"]),
                            "volume": int(r["volume"]),
                        }
                        for _, r in df_init.iterrows()
                    ]
                logger.info(
                    f"成功自本地快取 {os.path.basename(latest_cache)} 載入 {len(self.history_1m)} 根 1M K 線歷史數據！"
                )
                if backfill_fn is not None:
                    backfill_fn()
                return
            except Exception as e:
                logger.warning(f"嘗試自本地快取加載數據失敗: {e}，改採模擬數據暖機...")

        # Mock / fallback：產生 1800 根 1M K 線（足夠合成 60 根 30M K 線完成 Swing 與 ATR 暖機）
        rng = np.random.default_rng(42)
        base_price = 23000.0
        now = datetime.datetime.now().replace(second=0, microsecond=0)
        bars: List[Dict[str, Any]] = []
        for i in range(1800):
            ts = now - datetime.timedelta(minutes=1800 - i)
            o = base_price + float(rng.normal(0, 4.0))
            c = o + float(rng.normal(0, 4.5))
            h = max(o, c) + float(rng.exponential(2.0))
            l = min(o, c) - float(rng.exponential(2.0))
            vol = int(rng.integers(200, 1000))
            if i % 120 == 60:
                l -= 45.0
            if i % 120 == 100:
                h += 45.0
            bars.append({
                "ts": ts,
                "open": round(o, 1),
                "high": round(h, 1),
                "low": round(l, 1),
                "close": round(c, 1),
                "volume": vol,
            })
            base_price = c
        with self._lock:
            self.history_1m = bars
        logger.info(f"初始模擬歷史數據載入完畢，共 {len(self.history_1m)} 根 1M K 線。")

    def merge_bars(self, new_bars: List[Dict[str, Any]]) -> int:
        with self._lock:
            by_ts: Dict[datetime.datetime, Dict[str, Any]] = {}
            for bar in self.history_1m:
                ts = pd.to_datetime(bar["ts"]).to_pydatetime().replace(tzinfo=None)
                by_ts[ts] = {**bar, "ts": ts}
            added = 0
            for bar in new_bars:
                ts = pd.to_datetime(bar["ts"]).to_pydatetime().replace(tzinfo=None)
                if ts not in by_ts:
                    added += 1
                by_ts[ts] = {**bar, "ts": ts}
            sorted_ts = sorted(by_ts.keys())
            if len(sorted_ts) > self.max_history_bars:
                sorted_ts = sorted_ts[-self.max_history_bars:]
            self.history_1m = [by_ts[ts] for ts in sorted_ts]
            return added

    def backfill_gap(
        self,
        api: Any,
        resolve_contract_fn: Callable[[Any, str], Any],
        max_backfill_days: int = 7,
    ) -> None:
        with self._lock:
            if not self.history_1m:
                return
            last_ts = self.history_1m[-1]["ts"]
        now = datetime.datetime.now()
        gap = now - last_ts
        if gap <= datetime.timedelta(minutes=2):
            logger.info("快取資料已經夠新，不需要補拉缺口。")
            return

        fetch_start = last_ts + datetime.timedelta(minutes=1)
        max_start = now - datetime.timedelta(days=max_backfill_days)
        if fetch_start < max_start:
            logger.warning(
                f"⚠️ 快取缺口長達 {gap}，超過上限 {max_backfill_days} 天，只回補最近 {max_backfill_days} 天。"
            )
            fetch_start = max_start

        try:
            contract = resolve_contract_fn(api, self.contract_code)
            if contract is None:
                logger.warning(f"補拉缺口時找不到 {self.contract_code} 合約，沿用現有快取。")
                return

            start_str = fetch_start.strftime("%Y-%m-%d")
            end_str = now.strftime("%Y-%m-%d")
            logger.info(
                f"🔄 正在用 Shioaji API 補拉 {start_str} ~ {end_str} 的 1M K 線缺口（最後資料：{last_ts}）..."
            )
            kbars = api.kbars(contract=contract, start=start_str, end=end_str)
            if not kbars or len(kbars.ts) == 0:
                return

            df_new = pd.DataFrame({**kbars})
            df_new["ts"] = (pd.to_datetime(df_new["ts"]) - pd.Timedelta(minutes=1)).dt.floor("min")
            df_new = df_new.rename(
                columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
            )[["ts", "open", "high", "low", "close", "volume"]]
            df_new = df_new[df_new["ts"] > last_ts].drop_duplicates(subset=["ts"]).sort_values("ts")
            if df_new.empty:
                return

            new_bars = [
                {
                    "ts": pd.to_datetime(r["ts"]).to_pydatetime().replace(tzinfo=None),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": int(r["volume"]),
                }
                for _, r in df_new.iterrows()
            ]
            added = self.merge_bars(new_bars)
            logger.info(f"✅ 已回補 {added} 根 1M K 線，history_1m 共 {len(self.history_1m)} 根。")
            self.save_rolling_cache()
        except Exception as e:
            logger.warning(f"回補歷史 K 線缺口失敗: {e}")

    def save_rolling_cache(self) -> None:
        with self._lock:
            if not self.history_1m:
                return
            snapshot = list(self.history_1m[-self.max_history_bars:])
        try:
            cache_file = self.get_rolling_cache_path()
            parent = os.path.dirname(os.path.abspath(cache_file))
            os.makedirs(parent, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".cache_", suffix=".tmp", dir=parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                    pd.DataFrame(snapshot).to_csv(f, index=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, cache_file)
            except Exception:
                try:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            logger.info(f"💾 已將最新歷史資料（共 {len(snapshot)} 根）寫回滾動快取：{cache_file}")
        except Exception as e:
            logger.warning(f"寫回滾動快取失敗：{e}")

    def latest_price(self) -> Optional[float]:
        with self._lock:
            if self.current_bar_1m is not None:
                return float(self.current_bar_1m["close"])
            if self.history_1m:
                return float(self.history_1m[-1]["close"])
            return None
