import datetime
import os
from typing import Any
import numpy as np
import pandas as pd
import shioaji as sj
from smc_trader.config import DATA_CACHE_DIR


def _lookup_contract_in_container(container, key: str):
    """安全自 Shioaji 合約容器取出指定合約，相容 .get()、[] 與屬性存取。"""
    if container is None:
        return None
    if hasattr(container, "get"):
        try:
            c = container.get(key)
            if c is not None:
                return c
        except Exception:
            pass
    try:
        c = container[key]
        if c is not None:
            return c
    except (KeyError, TypeError, IndexError, Exception):
        pass
    try:
        c = getattr(container, key, None)
        if c is not None and not callable(c):
            return c
    except Exception:
        pass
    return None


def _iter_contracts_in_group(group):
    """安全迭代合約群組內的合約物件，相容 dict 與 Shioaji ContractGroup。"""
    if group is None:
        return []
    if isinstance(group, dict):
        return list(group.values())
    if hasattr(group, "values"):
        try:
            return list(group.values())
        except Exception:
            pass
    try:
        return list(group)
    except Exception:
        return []


def resolve_shioaji_contract(api, symbol: str = "MXFR1"):
    """安全取得 Shioaji 期貨合約物件（支援小台 MXF/MTX 與微台 TMF，嚴禁退回大台 TXF）。"""
    if api is None or not hasattr(api, "Contracts"):
        return None

    futures = getattr(api.Contracts, "Futures", None)
    if futures is None:
        return None

    sym = (symbol or "MXFR1").strip()
    sym_upper = sym.upper()
    is_txf_explicit = sym_upper.startswith("TXF")
    is_tmf = sym_upper.startswith("TMF")

    if is_txf_explicit:
        group_keys = ["TXF"]
        candidate_symbols = ["TXFR1"] if sym_upper == "TXF" else [sym]
    elif is_tmf:
        group_keys = ["TMF"]
        candidate_symbols = ["TMFR1"] if sym_upper == "TMF" else [sym, "TMFR1"]
    else:
        group_keys = ["MXF", "MTX"]
        candidate_symbols = []
        if sym_upper not in ("MXF", "MTX"):
            candidate_symbols.append(sym)
        for fallback_sym in ("MXFR1", "MTXR1"):
            if fallback_sym not in candidate_symbols:
                candidate_symbols.append(fallback_sym)

    for gk in group_keys:
        grp = _lookup_contract_in_container(futures, gk)
        if grp is None:
            continue
        for cand in candidate_symbols:
            c = _lookup_contract_in_container(grp, cand)
            if c is not None:
                code = str(getattr(c, "code", cand)).upper()
                if is_txf_explicit or not code.startswith("TXF"):
                    return c

    for cand in candidate_symbols:
        c = _lookup_contract_in_container(futures, cand)
        if c is not None:
            code = str(getattr(c, "code", cand)).upper()
            if is_txf_explicit or not code.startswith("TXF"):
                return c

    if not is_txf_explicit:
        target_prefix = "TMF" if is_tmf else "MXF"
        search_groups = ("TMF",) if is_tmf else ("MXF", "MTX")
        candidates = []
        for gk in search_groups:
            grp = _lookup_contract_in_container(futures, gk)
            for item in _iter_contracts_in_group(grp):
                code = str(getattr(item, "code", "")).upper()
                if code.startswith(target_prefix) and not code.startswith("TXF"):
                    delivery = str(getattr(item, "delivery_date", "") or "99999999")
                    candidates.append((delivery, code, item))
        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1]))
            return candidates[0][2]

    return None


def normalize_1m_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """冪等將 Shioaji bar-END 1M 時間戳（08:46..13:45、15:01..05:00）正規化為 bar-START。"""
    if df is None or df.empty or "ts" not in df.columns:
        return df.copy() if df is not None else pd.DataFrame()

    out = df.copy()
    ts = pd.to_datetime(out["ts"])
    t = ts.dt.time

    all_exact_min = bool((ts.dt.second == 0).all() and (ts.dt.microsecond == 0).all())
    cnt_0845 = int((t == datetime.time(8, 45)).sum())
    cnt_0846 = int((t == datetime.time(8, 46)).sum())
    cnt_1500 = int((t == datetime.time(15, 0)).sum())
    cnt_1501 = int((t == datetime.time(15, 1)).sum())
    cnt_1345 = int((t == datetime.time(13, 45)).sum())
    cnt_0459 = int((t == datetime.time(4, 59)).sum())
    cnt_0500 = int((t == datetime.time(5, 0)).sum())

    is_bar_end_dataset = all_exact_min and (
        (cnt_0845 == 0 and (cnt_0846 > 0 or cnt_1345 > 0))
        or (cnt_1500 == 0 and (cnt_1501 > 0 or (cnt_0500 > 0 and cnt_0500 >= max(1, cnt_0459 * 0.5))))
    )

    if is_bar_end_dataset:
        out["ts"] = ts - pd.Timedelta(minutes=1)
        out = out.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    elif cnt_1345 > 0 or (cnt_0500 > 0 and cnt_0500 >= max(2, cnt_0459 * 0.5)):
        mask = (ts.dt.second == 0) & (ts.dt.microsecond == 0) & (
            (t == datetime.time(13, 45)) | (t == datetime.time(5, 0))
        )
        out["ts"] = ts.where(~mask, ts - pd.Timedelta(minutes=1))
        out = out.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    else:
        out["ts"] = ts

    return out


def is_session_closing_bar(ts: Any, ltf_minutes: int = 5) -> bool:
    """判斷某根 1M 收盤時間戳（如 last_1m_ts）是否處於日盤 (13:45) 或夜盤 (05:00) 休市前最後一根 LTF 區間。"""
    dt = pd.to_datetime(ts)
    hm = dt.hour * 60 + dt.minute
    win = max(1, int(ltf_minutes))
    day_close_min = 13 * 60 + 45
    night_close_min = 5 * 60
    if (day_close_min - win) <= hm < day_close_min:
        return True
    if (night_close_min - win) <= hm < night_close_min:
        return True
    return False


def resample_timeframe(
    df_1m: pd.DataFrame,
    minutes: int,
    include_last_1m_ts: bool = True,
    session_anchored: bool = False,
) -> pd.DataFrame:
    """將 1M K 棒依日夜盤與缺口分段合成任意 N 分鐘 K 棒，並記錄每根內最後一筆 1M 時間戳 last_1m_ts。

    當 session_anchored=True 時：
    - 以各盤開盤起算整分切棒（例如日盤 60M 為 08:45, 09:45, 10:45, 11:45, 12:45），
      避免 08:45~08:59 被切出碎棒並被誤判為夜盤；
    - 支援 minutes=1440 (1D 交易日) 合成「夜盤 15:00 + 次日日盤 08:45~13:44」；
    - 額外輸出確定收盤時刻 bar_close_ts，確保無未來函數對齊。
    """
    if df_1m is None or df_1m.empty:
        cols = ["ts", "open", "high", "low", "close", "volume"]
        if include_last_1m_ts:
            cols.append("last_1m_ts")
        if session_anchored:
            cols.append("bar_close_ts")
        return pd.DataFrame(columns=cols)

    df_norm = normalize_1m_timestamps(df_1m)
    df_norm["ts"] = pd.to_datetime(df_norm["ts"])
    df_norm = df_norm.sort_values("ts").reset_index(drop=True)

    # 偵測是否為 mock 加速模式（每根約 10 秒）
    is_mock_scale = False
    if len(df_norm) >= 3:
        dt_diff = df_norm["ts"].diff().dropna()
        if len(dt_diff) and dt_diff.median() <= pd.Timedelta(seconds=15):
            is_mock_scale = True

    if not is_mock_scale:
        t_norm = df_norm["ts"].dt.time
        df_norm = df_norm[~((t_norm == datetime.time(13, 45)) | (t_norm == datetime.time(5, 0)))].reset_index(drop=True)

    if df_norm.empty:
        cols = ["ts", "open", "high", "low", "close", "volume"]
        if include_last_1m_ts:
            cols.append("last_1m_ts")
        if session_anchored:
            cols.append("bar_close_ts")
        return pd.DataFrame(columns=cols)

    if int(minutes) == 1 and not is_mock_scale:
        out = df_norm[["ts", "open", "high", "low", "close", "volume"]].copy()
        if include_last_1m_ts:
            out["last_1m_ts"] = out["ts"]
        if session_anchored:
            out["bar_close_ts"] = out["ts"] + pd.Timedelta(minutes=1)
        return out

    df_norm["ts_orig"] = df_norm["ts"]
    if is_mock_scale:
        rule = f"{int(minutes) * 10}s"
        res = (
            df_norm.set_index("ts")
            .resample(rule, label="left", closed="left")
            .agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
                "ts_orig": "max",
            })
            .dropna(subset=["open", "ts_orig"])
            .rename(columns={"ts_orig": "last_1m_ts"})
            .reset_index()
        )
        if session_anchored:
            res["bar_close_ts"] = res["ts"] + pd.Timedelta(seconds=int(minutes) * 10)
        if not include_last_1m_ts:
            res = res.drop(columns=["last_1m_ts"])
        return res

    if session_anchored:
        ts_s = df_norm["ts"]
        t_s = ts_s.dt.time
        is_day = (t_s >= datetime.time(8, 45)) & (t_s < datetime.time(13, 45))

        if int(minutes) == 1440:
            prev_is_day = is_day.shift(1, fill_value=bool(is_day.iloc[0]))
            dates = ts_s.dt.date
            prev_dates = dates.shift(1, fill_value=dates.iloc[0])
            dt_diff = ts_s.diff()
            new_td = (
                (prev_is_day & (~is_day))
                | (prev_is_day & is_day & (dates != prev_dates))
                | ((~prev_is_day) & (~is_day) & dt_diff.gt(pd.Timedelta(hours=18)).fillna(False))
            )
            df_norm["td_id"] = new_td.cumsum()
            res = (
                df_norm.groupby("td_id", sort=True, as_index=False)
                .agg(
                    ts=("ts", "first"),
                    open=("open", "first"),
                    high=("high", "max"),
                    low=("low", "min"),
                    close=("close", "last"),
                    volume=("volume", "sum"),
                    last_1m_ts=("ts", "max"),
                )
                .drop(columns=["td_id"])
            )
            last_t = res["last_1m_ts"].dt.time
            last_norm = res["last_1m_ts"].dt.normalize()
            m_night_pm = last_t >= datetime.time(15, 0)
            res["bar_close_ts"] = last_norm + pd.to_timedelta(
                np.where(m_night_pm, 1, 0), unit="D"
            ) + pd.Timedelta(hours=13, minutes=45)
            if not include_last_1m_ts:
                res = res.drop(columns=["last_1m_ts"])
            return res

        day_norm = ts_s.dt.normalize()
        is_night_ev = t_s >= datetime.time(15, 0)
        is_night_am = t_s < datetime.time(5, 0)

        anchor = day_norm + pd.Timedelta(hours=8, minutes=45)
        sess_close = day_norm + pd.Timedelta(hours=13, minutes=45)
        anchor = anchor.where(is_day, (day_norm + pd.Timedelta(hours=15)).where(is_night_ev, day_norm - pd.Timedelta(days=1) + pd.Timedelta(hours=15)))
        sess_close = sess_close.where(is_day, (day_norm + pd.Timedelta(days=1, hours=5)).where(is_night_ev, day_norm + pd.Timedelta(hours=5)))

        other_mask = ~(is_day | is_night_ev | is_night_am)
        if bool(other_mask.any()):
            anchor = anchor.where(~other_mask, ts_s.dt.floor(f"{int(minutes)}min"))
            sess_close = sess_close.where(~other_mask, day_norm + pd.Timedelta(days=1))

        offset_min = ((ts_s - anchor).dt.total_seconds() // 60).astype(np.int64)
        bin_idx = offset_min // int(minutes)
        bin_start = anchor + pd.to_timedelta(bin_idx * int(minutes), unit="m")
        raw_close = bin_start + pd.Timedelta(minutes=int(minutes))
        bar_close = pd.Series(np.where(raw_close < sess_close, raw_close, sess_close), index=df_norm.index)

        df_norm["_bin_ts"] = bin_start
        df_norm["_bar_close_ts"] = pd.to_datetime(bar_close)
        res = (
            df_norm.groupby("_bin_ts", sort=True, as_index=False)
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
                last_1m_ts=("ts_orig", "max"),
                bar_close_ts=("_bar_close_ts", "first"),
            )
            .rename(columns={"_bin_ts": "ts"})
        )
        if not include_last_1m_ts:
            res = res.drop(columns=["last_1m_ts"])
        return res

    sess_day = (df_norm["ts"].dt.time >= datetime.time(8, 45)) & (
        df_norm["ts"].dt.time <= datetime.time(13, 45)
    )
    gap = df_norm["ts"].diff().gt(pd.Timedelta(hours=2)) | (sess_day != sess_day.shift(1))
    df_norm["seg"] = gap.cumsum()

    rule = f"{int(minutes)}min"
    parts = []
    for _, g in df_norm.groupby("seg", sort=False):
        r = (
            g.set_index("ts")
            .resample(rule, label="left", closed="left")
            .agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
                "ts_orig": "max",
            })
            .dropna(subset=["open", "ts_orig"])
            .rename(columns={"ts_orig": "last_1m_ts"})
            .reset_index()
        )
        parts.append(r)

    out = pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)
    if not include_last_1m_ts:
        out = out.drop(columns=["last_1m_ts"])
    return out


def compute_bar_close_ts(
    ts_series: pd.Series,
    minutes: int,
    is_mock: bool = False,
    session_anchored: bool = False,
) -> pd.Series:
    """計算合成 K 線在真實市場無未來函數的確定收盤時刻（含日盤 13:45 與夜盤 05:00 收盤截斷）。"""
    ts = pd.to_datetime(ts_series)
    if len(ts) == 0:
        return ts
    if is_mock:
        return ts + pd.Timedelta(seconds=int(minutes) * 10)

    if session_anchored and int(minutes) == 1440:
        t = ts.dt.time
        m_pm = t >= datetime.time(15, 0)
        return ts.dt.normalize() + pd.to_timedelta(np.where(m_pm, 1, 0), unit="D") + pd.Timedelta(hours=13, minutes=45)

    raw_end = ts + pd.Timedelta(minutes=int(minutes))
    day_close = ts.dt.normalize() + pd.Timedelta(hours=13, minutes=45)
    night_close = ts.dt.normalize() + pd.Timedelta(hours=5)

    out = raw_end.copy()
    mask_day = (ts.dt.hour >= 8) & (ts < day_close) & (raw_end > day_close)
    if session_anchored:
        mask_night_ev = (ts.dt.time >= datetime.time(15, 0)) & (raw_end > ts.dt.normalize() + pd.Timedelta(days=1, hours=5))
        mask_night_am = (ts < night_close) & (raw_end > night_close)
        out = out.mask(mask_day, day_close)
        out = out.mask(mask_night_ev, ts.dt.normalize() + pd.Timedelta(days=1, hours=5))
        out = out.mask(mask_night_am, night_close)
    else:
        mask_night = (ts < night_close) & (raw_end > night_close)
        out = out.mask(mask_day, day_close)
        out = out.mask(mask_night, night_close)
    return out


def resample_to_5m(df_1m: pd.DataFrame) -> pd.DataFrame:
    """向後相容：合成 5M K 線（不含 last_1m_ts 額外欄位）。"""
    return resample_timeframe(df_1m, minutes=5, include_last_1m_ts=False)


class DataProvider:
    def get_1m_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        raise NotImplementedError


class ShioajiDataProvider(DataProvider):
    """永豐金證券 Shioaji API 資料供應器。"""

    def __init__(self, api_key: str, secret_key: str, simulation: bool = True):
        super().__init__()
        self.api_key = api_key
        self.secret_key = secret_key
        self.simulation = simulation
        self.api = None

    def _login(self):
        if self.api is not None:
            return True
        if not self.api_key or not self.secret_key:
            raise ValueError("Shioaji 登入失敗：未提供 api_key 或 secret_key")
        print(f"正在登入 Shioaji API (模擬模式: {self.simulation})...")
        self.api = sj.Shioaji(simulation=self.simulation)
        try:
            self.api.login(api_key=self.api_key, secret_key=self.secret_key, receive_window=60000)
            print("Shioaji 登入成功！")
            return True
        except Exception as e:
            self.api = None
            raise ConnectionError(f"Shioaji 登入過程中發生異常: {str(e)}")

    def _resolve_contract(self, api, symbol: str = "MXFR1"):
        return resolve_shioaji_contract(api, symbol=symbol)

    def get_1m_data(self, start_date: str, end_date: str, symbol: str = "TXFR1") -> pd.DataFrame:
        cache_file = os.path.join(DATA_CACHE_DIR, f"shioaji_{symbol}_{start_date}_{end_date}.csv")
        if os.path.exists(cache_file):
            print(f"從快取載入歷史數據: {cache_file}")
            df = pd.read_csv(cache_file)
            df["ts"] = pd.to_datetime(df["ts"])
            return normalize_1m_timestamps(df)

        self._login()
        print(f"尋找台指期合約: {symbol}...")
        try:
            target_symbol = "TXFR1" if symbol in ["TXFR1", "TXF"] else symbol
            contract = self._resolve_contract(self.api, target_symbol)
            if contract is None:
                raise ValueError(f"找不到指定的期貨合約: {target_symbol}")

            print(f"成功取得合約: {contract.code} - {contract.name}")
            start_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d")

            sub_intervals = []
            curr_start = start_dt
            while curr_start <= end_dt:
                curr_end = min(curr_start + datetime.timedelta(days=28), end_dt)
                sub_intervals.append((curr_start.strftime("%Y-%m-%d"), curr_end.strftime("%Y-%m-%d")))
                curr_start = curr_end + datetime.timedelta(days=1)

            all_dfs = []
            for idx, (sub_start, sub_end) in enumerate(sub_intervals):
                print(f"  [{idx + 1}/{len(sub_intervals)}] 下載子區間: {sub_start} 至 {sub_end}...")
                try:
                    kbars = self.api.kbars(contract=contract, start=sub_start, end=sub_end)
                except Exception as sub_err:
                    print(f"  警告：子區間 {sub_start} 至 {sub_end} 獲取失敗 ({str(sub_err)})，跳過。")
                    continue
                if not kbars or len(kbars.ts) == 0:
                    continue

                df_sub = pd.DataFrame({**kbars})
                df_sub["ts"] = pd.to_datetime(df_sub["ts"]) - pd.Timedelta(minutes=1)
                df_sub = df_sub.rename(columns={
                    "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
                })[["ts", "open", "high", "low", "close", "volume"]]
                all_dfs.append(df_sub)

            if not all_dfs:
                raise ValueError("Shioaji API 未在任何子區間中回傳 K 線數據")

            df = pd.concat(all_dfs, ignore_index=True)
            df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
            df.to_csv(cache_file, index=False)
            print(f"歷史數據已下載並合併存入快取: {cache_file} (共 {len(df)} 筆)")
            return df
        except Exception as e:
            raise RuntimeError(f"獲取歷史數據失敗: {str(e)}")


class MockDataProvider(DataProvider):
    """支援 24H（日盤 08:45–13:44 ＋ 夜盤 15:00–04:59）的多週期模擬 1M 數據生成器。"""

    def __init__(self, seed: int = 42, include_night: bool = True):
        super().__init__()
        self.seed = seed
        self.include_night = include_night

    def get_1m_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        days = pd.date_range(start=start_dt, end=end_dt, freq="B")

        all_dfs = []
        base_price = 23000.0
        print(f"正在生成 {len(days)} 個交易日（含日夜盤）的模擬 1M K 線數據...")

        for d_idx, day in enumerate(days):
            sessions = [(datetime.datetime.combine(day.date(), datetime.time(8, 45)), 300)]
            if self.include_night:
                sessions.append((datetime.datetime.combine(day.date(), datetime.time(15, 0)), 840))

            for s_idx, (sess_start, n_bars) in enumerate(sessions):
                ts_list = [sess_start + datetime.timedelta(minutes=i) for i in range(n_bars)]
                t = np.linspace(0, 3 * np.pi, n_bars)
                bias = 1.0 if ((d_idx + s_idx) % 3 != 1) else -1.0
                wave = bias * (180.0 * (t / (3 * np.pi)) + 90.0 * np.sin(t) - 45.0 * np.sin(2.5 * t))
                noise = np.cumsum(rng.normal(0, 3.5, n_bars))
                prices = base_price + wave + noise

                opens, highs, lows, closes, volumes = [], [], [], [], []
                for i in range(n_bars):
                    p = prices[i]
                    prev_c = closes[-1] if i > 0 else p
                    o = prev_c + float(rng.normal(0, 1.0))
                    c = float(p)
                    h = max(o, c) + float(rng.exponential(2.5))
                    l = min(o, c) - float(rng.exponential(2.5))
                    vol = int(rng.integers(200, 900))

                    # 定期注入 5M 級別 Sweep 插針與反彈結構，方便測試 30M/5M 偵測與撮合
                    if i > 60 and i % 150 == 74:
                        if bias > 0:
                            l = min(o, c) - 85.0
                            c = o + 12.0
                            h = max(h, c + 4.0)
                        else:
                            h = max(o, c) + 85.0
                            c = o - 12.0
                            l = min(l, c - 4.0)
                        vol = int(rng.integers(2500, 4500))

                    opens.append(round(o, 1))
                    highs.append(round(h, 1))
                    lows.append(round(l, 1))
                    closes.append(round(c, 1))
                    volumes.append(vol)

                all_dfs.append(
                    pd.DataFrame({
                        "ts": ts_list,
                        "open": opens,
                        "high": highs,
                        "low": lows,
                        "close": closes,
                        "volume": volumes,
                    })
                )
                base_price = closes[-1] + float(rng.normal(0, 15.0))

        if not all_dfs:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
        return pd.concat(all_dfs, ignore_index=True)
