import datetime
from typing import Optional, Tuple
import numpy as np
import pandas as pd

from smc_trader.data_provider import compute_bar_close_ts, is_session_closing_bar


class SMCDetector:
    """多週期無未來函數 SMC & SNR 策略特徵偵測器（支援 30M/5M 全天 24H 與無量綱百分比緩衝）。"""

    def __init__(
        self,
        swing_window_5m: int = 5,
        swing_window_1m: int = 3,
        swing_window_htf: Optional[int] = None,
        swing_window_ltf: Optional[int] = None,
        htf_minutes: int = 30,
        ltf_minutes: int = 5,
        volume_ma_period: int = 20,
        volume_mult: float = 1.3,
        atr_period: int = 14,
        atr_ma_period: int = 20,
        atr_mult: float = 0.9,
        pullback_buffer_pts: float = 20.0,
        pullback_buffer_atr_mult: float = 1.0,
        pullback_buffer_min: float = 10.0,
        pullback_buffer_max: float = 120.0,
        htf_buffer_scale_mode: str = "pct",
        htf_buffer_min_pct: float = 0.0004,
        htf_buffer_max_pct: float = 0.0050,
        atr_5m_period: int = 14,
        cisd_time_filter: bool = False,
        continuous_session_indicators: bool = False,
    ):
        self.swing_window_5m = int(swing_window_htf if swing_window_htf is not None else swing_window_5m)
        self.swing_window_1m = int(swing_window_ltf if swing_window_ltf is not None else swing_window_1m)
        self.swing_window_htf = self.swing_window_5m
        self.swing_window_ltf = self.swing_window_1m
        self.htf_minutes = int(htf_minutes)
        self.ltf_minutes = int(ltf_minutes)
        self.volume_ma_period = int(volume_ma_period)
        self.volume_mult = float(volume_mult)
        self.atr_period = int(atr_period)
        self.atr_ma_period = int(atr_ma_period)
        self.atr_mult = float(atr_mult)
        self.pullback_buffer_pts = float(pullback_buffer_pts)
        self.pullback_buffer_atr_mult = float(pullback_buffer_atr_mult)
        self.pullback_buffer_min = float(pullback_buffer_min)
        self.pullback_buffer_max = float(pullback_buffer_max)
        self.htf_buffer_scale_mode = htf_buffer_scale_mode
        self.htf_buffer_min_pct = float(htf_buffer_min_pct)
        self.htf_buffer_max_pct = float(htf_buffer_max_pct)
        self.atr_5m_period = int(atr_5m_period)
        self.cisd_time_filter = bool(cisd_time_filter)
        self.continuous_session_indicators = bool(continuous_session_indicators)

    def detect_swings(self, df: pd.DataFrame, window: int) -> pd.DataFrame:
        df = df.copy()
        n = len(df)
        is_sh_arr = np.zeros(n, dtype=bool)
        is_sl_arr = np.zeros(n, dtype=bool)
        sh_val_arr = np.full(n, np.nan)
        sl_val_arr = np.full(n, np.nan)

        highs = df["high"].values
        lows = df["low"].values

        for i in range(window, n - window):
            val_h = highs[i]
            val_l = lows[i]

            is_sh = True
            for w in range(1, window + 1):
                if highs[i - w] >= val_h or highs[i + w] > val_h:
                    is_sh = False
                    break

            is_sl = True
            for w in range(1, window + 1):
                if lows[i - w] <= val_l or lows[i + w] < val_l:
                    is_sl = False
                    break

            if is_sh:
                is_sh_arr[i] = True
                sh_val_arr[i] = val_h
            if is_sl:
                is_sl_arr[i] = True
                sl_val_arr[i] = val_l

        df["is_swing_high"] = is_sh_arr
        df["is_swing_low"] = is_sl_arr
        df["swing_high_val"] = sh_val_arr
        df["swing_low_val"] = sl_val_arr
        return df

    @staticmethod
    def _is_settlement_rollover(
        ts_series: pd.Series,
        close_series: Optional[pd.Series] = None,
        timeframe_minutes: Optional[int] = None,
    ) -> pd.Series:
        if len(ts_series) == 0:
            return pd.Series(False, index=ts_series.index, dtype=bool)
        ts = pd.to_datetime(ts_series)
        is_third_wed = (ts.dt.weekday == 2) & (ts.dt.day >= 15) & (ts.dt.day <= 21)
        if timeframe_minutes is not None and int(timeframe_minutes) >= 1440:
            return is_third_wed.fillna(False)
        prev_ts = ts.shift(1)
        same_day = ts.dt.date == prev_ts.dt.date
        crossed_1330 = (
            same_day
            & (prev_ts.dt.time < datetime.time(13, 30))
            & (ts.dt.time >= datetime.time(13, 30))
        )
        rollover = is_third_wed & crossed_1330
        if close_series is not None:
            crossed_window = (
                same_day
                & (prev_ts.dt.time >= datetime.time(13, 25))
                & (prev_ts.dt.time < datetime.time(13, 32))
                & (ts.dt.time >= datetime.time(13, 30))
            )
            big_jump = (close_series - close_series.shift(1)).abs() > 180.0
            rollover = rollover | (crossed_window & big_jump)
        return rollover.fillna(False)

    @staticmethod
    def _is_mock_accelerated(ts_series: pd.Series) -> bool:
        if len(ts_series) < 3:
            return False
        ts = pd.to_datetime(ts_series)
        if not bool((ts.dt.second != 0).any()):
            return False
        diffs = ts.sort_values().diff().dropna()
        pos_diffs = diffs[diffs > pd.Timedelta(0)]
        return bool(len(pos_diffs) and pos_diffs.median() <= pd.Timedelta(seconds=60))

    def process_htf_structure(
        self, df_htf: pd.DataFrame, htf_minutes: Optional[int] = None
    ) -> pd.DataFrame:
        """在大週期 K 線（如 30M）上辨識已確認 Swing 與新鮮 BOS 趨勢，動態計算跨棒缺口與百分比緩衝。"""
        eff_htf_min = int(htf_minutes if htf_minutes is not None else self.htf_minutes)
        df = df_htf.sort_values("ts").reset_index(drop=True)
        df["ts"] = pd.to_datetime(df["ts"])
        df = self.detect_swings(df, self.swing_window_htf)

        if df.empty:
            df["confirmed_swing_high"] = pd.Series(dtype=float)
            df["confirmed_swing_low"] = pd.Series(dtype=float)
            df["active_break_level"] = pd.Series(dtype=float)
            df["atr_5m"] = pd.Series(dtype=float)
            df["trend_5m"] = pd.Series(dtype=object)
            df["available_ts"] = pd.Series(dtype="datetime64[ns]")
            return df

        roll_ts = (
            pd.to_datetime(df["bar_close_ts"])
            if (eff_htf_min >= 1440 and "bar_close_ts" in df.columns)
            else df["ts"]
        )
        rollover = self._is_settlement_rollover(roll_ts, df["close"], timeframe_minutes=eff_htf_min)
        if eff_htf_min >= 1440:
            session_break = df["ts"].diff().gt(pd.Timedelta(days=5)) | rollover
        else:
            sess_day = (df["ts"].dt.time >= datetime.time(8, 45)) & (
                df["ts"].dt.time <= datetime.time(13, 45)
            )
            gap_thresh = pd.Timedelta(minutes=max(15, eff_htf_min * 2 + 5))
            session_break = df["ts"].diff().gt(gap_thresh) | (sess_day != sess_day.shift(1)) | rollover
        session_id = session_break.cumsum()

        prev_close = df.groupby(session_id)["close"].shift(1)
        tr = pd.concat(
            [
                df["high"] - df["low"],
                (df["high"] - prev_close).abs(),
                (df["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1, skipna=True)
        if self.continuous_session_indicators:
            if eff_htf_min >= 1440:
                atr_group_id = df["ts"].diff().gt(pd.Timedelta(days=5)).cumsum()
            else:
                atr_group_id = (df["ts"].diff().gt(pd.Timedelta(days=5)) | rollover).cumsum()
        else:
            atr_group_id = session_id
        atr_arr = tr.groupby(atr_group_id).transform(
            lambda x: x.rolling(window=self.atr_5m_period, min_periods=1).mean()
        ).values
        df["atr_5m"] = atr_arr
        df["atr_htf"] = atr_arr

        last_sh = np.nan
        last_sl = np.nan
        current_trend = "NONE"
        active_break_level = np.nan
        consumed_sh = np.nan
        consumed_sl = np.nan

        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        is_sh_arr = df["is_swing_high"].values
        is_sl_arr = df["is_swing_low"].values
        roll_arr = (
            np.zeros(len(df), dtype=bool)
            if eff_htf_min >= 1440
            else rollover.values
        )

        n = len(df)
        confirmed_sh_arr = np.full(n, np.nan)
        confirmed_sl_arr = np.full(n, np.nan)
        active_break_arr = np.full(n, np.nan)
        trend_arr = []
        last_rollover_idx = 0

        for i in range(n):
            if roll_arr[i]:
                current_trend = "NONE"
                active_break_level = consumed_sh = consumed_sl = last_sh = last_sl = np.nan
                last_rollover_idx = i

            confirm_idx = i - self.swing_window_htf
            if confirm_idx >= last_rollover_idx:
                if is_sh_arr[confirm_idx]:
                    last_sh = highs[confirm_idx]
                if is_sl_arr[confirm_idx]:
                    last_sl = lows[confirm_idx]

            confirmed_sh_arr[i] = last_sh
            confirmed_sl_arr[i] = last_sl

            if self.htf_buffer_scale_mode == "pct":
                if not np.isnan(atr_arr[i]):
                    dynamic_buffer = float(
                        np.clip(
                            atr_arr[i] * self.pullback_buffer_atr_mult,
                            closes[i] * self.htf_buffer_min_pct,
                            closes[i] * self.htf_buffer_max_pct,
                        )
                    )
                else:
                    dynamic_buffer = float(closes[i] * 0.001)
            else:
                if not np.isnan(atr_arr[i]):
                    dynamic_buffer = float(
                        np.clip(
                            atr_arr[i] * self.pullback_buffer_atr_mult,
                            self.pullback_buffer_min,
                            self.pullback_buffer_max,
                        )
                    )
                else:
                    dynamic_buffer = self.pullback_buffer_pts

            fresh_bullish_bos = (
                not np.isnan(last_sh)
                and closes[i] > (last_sh + dynamic_buffer)
                and (np.isnan(consumed_sh) or last_sh > consumed_sh)
            )
            fresh_bearish_bos = (
                not np.isnan(last_sl)
                and closes[i] < (last_sl - dynamic_buffer)
                and (np.isnan(consumed_sl) or last_sl < consumed_sl)
            )

            if fresh_bullish_bos:
                current_trend = "BULLISH"
                active_break_level = last_sh
                consumed_sh = last_sh
                consumed_sl = np.nan
            elif fresh_bearish_bos:
                current_trend = "BEARISH"
                active_break_level = last_sl
                consumed_sl = last_sl
                consumed_sh = np.nan
            else:
                if (
                    current_trend == "BULLISH"
                    and not np.isnan(active_break_level)
                    and closes[i] < (active_break_level - dynamic_buffer)
                ):
                    current_trend = "NONE"
                    active_break_level = np.nan
                    consumed_sh = np.nan
                elif (
                    current_trend == "BEARISH"
                    and not np.isnan(active_break_level)
                    and closes[i] > (active_break_level + dynamic_buffer)
                ):
                    current_trend = "NONE"
                    active_break_level = np.nan
                    consumed_sl = np.nan

            trend_arr.append(current_trend)
            active_break_arr[i] = active_break_level

        df["confirmed_swing_high"] = confirmed_sh_arr
        df["confirmed_swing_low"] = confirmed_sl_arr
        df["active_break_level"] = active_break_arr
        df["trend_5m"] = trend_arr

        is_mock = self._is_mock_accelerated(df["ts"])
        if "bar_close_ts" in df.columns and not is_mock:
            df["available_ts"] = pd.to_datetime(df["bar_close_ts"])
        else:
            df["available_ts"] = compute_bar_close_ts(df["ts"], eff_htf_min, is_mock=is_mock)

        return df

    def process_5m_structure(self, df_5m: pd.DataFrame) -> pd.DataFrame:
        """向後相容別名。"""
        return self.process_htf_structure(df_5m, htf_minutes=self.htf_minutes)

    def process_ltf_signals(
        self,
        df_ltf: pd.DataFrame,
        df_htf_processed: pd.DataFrame,
        htf_minutes: Optional[int] = None,
        ltf_minutes: Optional[int] = None,
    ) -> pd.DataFrame:
        """在 LTF（如 5M）上辨識 Sweep、MSS、FVG、OB 與 CISD，並嚴格無未來函數對齊 HTF 趨勢。"""
        eff_htf_min = int(htf_minutes if htf_minutes is not None else self.htf_minutes)
        eff_ltf_min = int(ltf_minutes if ltf_minutes is not None else self.ltf_minutes)

        df_l = df_ltf.sort_values("ts").reset_index(drop=True)
        df_l["ts"] = pd.to_datetime(df_l["ts"])
        df_l = self.detect_swings(df_l, self.swing_window_ltf)

        if df_l.empty:
            return df_l

        is_mock = self._is_mock_accelerated(df_l["ts"])
        if "bar_close_ts" in df_l.columns and not is_mock:
            df_l["decision_ts"] = pd.to_datetime(df_l["bar_close_ts"])
        else:
            df_l["decision_ts"] = compute_bar_close_ts(df_l["ts"], eff_ltf_min, is_mock=is_mock)

        for col in ["trend_5m", "confirmed_swing_high", "confirmed_swing_low", "active_break_level", "atr_htf"]:
            if col in df_l.columns:
                df_l = df_l.drop(columns=[col])

        if df_htf_processed is not None and not df_htf_processed.empty:
            htf_lk = df_htf_processed.copy()
            if "available_ts" not in htf_lk.columns:
                step_htf = pd.Timedelta(seconds=eff_htf_min * 10) if is_mock else pd.Timedelta(minutes=eff_htf_min)
                htf_lk["available_ts"] = pd.to_datetime(htf_lk["ts"]) + step_htf
            keep_h_cols = ["available_ts", "trend_5m", "confirmed_swing_high", "confirmed_swing_low", "active_break_level"]
            if "atr_htf" in htf_lk.columns:
                keep_h_cols.append("atr_htf")
            elif "atr_5m" in htf_lk.columns:
                htf_lk["atr_htf"] = htf_lk["atr_5m"]
                keep_h_cols.append("atr_htf")
            htf_lk = htf_lk[keep_h_cols].dropna(subset=["available_ts"]).sort_values("available_ts").reset_index(drop=True)
            df_l = pd.merge_asof(
                df_l.sort_values("decision_ts").reset_index(drop=True),
                htf_lk,
                left_on="decision_ts",
                right_on="available_ts",
                direction="backward",
            ).drop(columns=["available_ts"])
            df_l = df_l.sort_values("ts").reset_index(drop=True)
        else:
            df_l["trend_5m"] = "NONE"
            df_l["confirmed_swing_high"] = np.nan
            df_l["confirmed_swing_low"] = np.nan
            df_l["active_break_level"] = np.nan

        df_l["trend_5m"] = df_l["trend_5m"].fillna("NONE")

        df_l["session_type"] = np.where(
            (df_l["ts"].dt.time >= datetime.time(8, 45)) & (df_l["ts"].dt.time <= datetime.time(13, 45)),
            "Day",
            "Night",
        )
        rollover_l = self._is_settlement_rollover(df_l["ts"], df_l["close"], timeframe_minutes=eff_ltf_min)
        ltf_gap = pd.Timedelta(minutes=max(15, eff_ltf_min * 2 + 5))
        session_break = (
            df_l["ts"].diff().gt(ltf_gap)
            | df_l["session_type"].ne(df_l["session_type"].shift(1))
            | rollover_l
        )
        session_id_l = session_break.cumsum()
        ind_group_l = (
            (df_l["ts"].diff().gt(pd.Timedelta(days=5)) | rollover_l).cumsum()
            if self.continuous_session_indicators
            else session_id_l
        )

        df_l["vol_ma"] = df_l.groupby(ind_group_l)["volume"].transform(
            lambda x: x.rolling(window=self.volume_ma_period, min_periods=1).mean()
        )
        df_l["is_vol_spike"] = df_l["volume"] >= (df_l["vol_ma"] * self.volume_mult)

        prev_close = df_l.groupby(session_id_l)["close"].shift(1)
        df_l["tr"] = pd.concat(
            [
                df_l["high"] - df_l["low"],
                (df_l["high"] - prev_close).abs(),
                (df_l["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        df_l["atr"] = df_l.groupby(ind_group_l)["tr"].transform(
            lambda x: x.rolling(window=self.atr_period, min_periods=self.atr_period).mean()
        )
        df_l["atr_ma"] = df_l.groupby(ind_group_l)["atr"].transform(
            lambda x: x.rolling(window=self.atr_ma_period, min_periods=1).mean()
        )

        df_l["is_volatile"] = True
        valid_atr = df_l["atr"].notna() & df_l["atr_ma"].notna()
        df_l.loc[valid_atr, "is_volatile"] = df_l.loc[valid_atr, "atr"] >= (
            df_l.loc[valid_atr, "atr_ma"] * self.atr_mult
        )

        n = len(df_l)
        highs = df_l["high"].values
        lows = df_l["low"].values
        closes = df_l["close"].values
        opens = df_l["open"].values
        is_sh = df_l["is_swing_high"].values
        is_sl = df_l["is_swing_low"].values
        is_vol_spike = df_l["is_vol_spike"].values
        roll_arr = rollover_l.values

        sweep_low_arr = np.zeros(n, dtype=bool)
        sweep_high_arr = np.zeros(n, dtype=bool)
        mss_bullish_arr = np.zeros(n, dtype=bool)
        mss_bearish_arr = np.zeros(n, dtype=bool)
        cisd_bullish_arr = np.zeros(n, dtype=bool)
        cisd_bearish_arr = np.zeros(n, dtype=bool)

        bullish_ob_low_arr = np.full(n, np.nan)
        bullish_ob_high_arr = np.full(n, np.nan)
        bearish_ob_low_arr = np.full(n, np.nan)
        bearish_ob_high_arr = np.full(n, np.nan)
        bullish_fvg_low_arr = np.full(n, np.nan)
        bullish_fvg_high_arr = np.full(n, np.nan)
        bearish_fvg_low_arr = np.full(n, np.nan)
        bearish_fvg_high_arr = np.full(n, np.nan)
        confirmed_sh_arr = np.full(n, np.nan)
        confirmed_sl_arr = np.full(n, np.nan)
        leg_high_arr = np.full(n, np.nan)
        leg_low_arr = np.full(n, np.nan)

        if self.cisd_time_filter:
            secs = (df_l["ts"] - df_l["ts"].dt.normalize()).dt.total_seconds().values
            cisd_time_valid = (secs >= 9 * 3600) & (secs <= 11 * 3600)
        else:
            cisd_time_valid = np.ones(n, dtype=bool)

        last_sh_l = np.nan
        last_sl_l = np.nan
        leg_high_l = np.nan
        leg_low_l = np.nan
        last_bullish_ob: Optional[Tuple[float, float]] = None
        last_bearish_ob: Optional[Tuple[float, float]] = None
        sweep_low_active = False
        sweep_low_idx = -1
        sweep_high_active = False
        sweep_high_idx = -1
        last_roll_idx = 0

        for i in range(n):
            if roll_arr[i]:
                last_sh_l = last_sl_l = leg_high_l = leg_low_l = np.nan
                last_bullish_ob = None
                last_bearish_ob = None
                sweep_low_active = False
                sweep_high_active = False
                last_roll_idx = i

            confirm_idx = i - self.swing_window_ltf
            if confirm_idx >= last_roll_idx:
                if is_sh[confirm_idx]:
                    last_sh_l = highs[confirm_idx]
                    if np.isnan(leg_high_l) or last_sh_l > leg_high_l:
                        leg_high_l = last_sh_l
                if is_sl[confirm_idx]:
                    last_sl_l = lows[confirm_idx]
                    if np.isnan(leg_low_l) or last_sl_l < leg_low_l:
                        leg_low_l = last_sl_l

            if i >= last_roll_idx + 2 and highs[i - 2] < lows[i]:
                bullish_fvg_low_arr[i] = highs[i - 2]
                bullish_fvg_high_arr[i] = lows[i]
            if i >= last_roll_idx + 2 and lows[i - 2] > highs[i]:
                bearish_fvg_low_arr[i] = highs[i]
                bearish_fvg_high_arr[i] = lows[i - 2]

            if not np.isnan(last_sl_l) and lows[i] < last_sl_l and closes[i] >= last_sl_l:
                sweep_low_arr[i] = True
                sweep_low_active = True
                sweep_low_idx = i
                if np.isnan(leg_low_l) or lows[i] < leg_low_l:
                    leg_low_l = lows[i]

            if not np.isnan(last_sh_l) and highs[i] > last_sh_l and closes[i] <= last_sh_l:
                sweep_high_arr[i] = True
                sweep_high_active = True
                sweep_high_idx = i
                if np.isnan(leg_high_l) or highs[i] > leg_high_l:
                    leg_high_l = highs[i]

            if not np.isnan(leg_low_l) and closes[i] < leg_low_l:
                sweep_low_active = False
                leg_low_l = np.nan
            if not np.isnan(leg_high_l) and closes[i] > leg_high_l:
                sweep_high_active = False
                leg_high_l = np.nan

            confirmed_sh_arr[i] = last_sh_l
            confirmed_sl_arr[i] = last_sl_l
            leg_high_arr[i] = leg_high_l
            leg_low_arr[i] = leg_low_l

            if not sweep_low_active and not np.isnan(last_sh_l) and closes[i] > last_sh_l:
                leg_low_l = np.nan
            if not sweep_high_active and not np.isnan(last_sl_l) and closes[i] < last_sl_l:
                leg_high_l = np.nan

            prev_bullish_ob = last_bullish_ob
            prev_bearish_ob = last_bearish_ob
            new_bullish_ob: Optional[Tuple[float, float]] = None
            new_bearish_ob: Optional[Tuple[float, float]] = None

            if sweep_low_active and not np.isnan(last_sh_l) and closes[i] > last_sh_l:
                mss_bullish_arr[i] = True
                sweep_low_active = False
                leg_low_l = np.nan
                ob_low = ob_high = np.nan
                start_search = max(last_roll_idx, sweep_low_idx)
                for idx in range(i, start_search - 1, -1):
                    if idx >= 0 and closes[idx] < opens[idx]:
                        ob_low, ob_high = lows[idx], highs[idx]
                        break
                if np.isnan(ob_low):
                    min_idx = start_search + int(np.argmin(lows[start_search : i + 1]))
                    ob_low, ob_high = lows[min_idx], highs[min_idx]
                new_bullish_ob = (ob_low, ob_high)

            if sweep_high_active and not np.isnan(last_sl_l) and closes[i] < last_sl_l:
                mss_bearish_arr[i] = True
                sweep_high_active = False
                leg_high_l = np.nan
                ob_low = ob_high = np.nan
                start_search = max(last_roll_idx, sweep_high_idx)
                for idx in range(i, start_search - 1, -1):
                    if idx >= 0 and closes[idx] > opens[idx]:
                        ob_low, ob_high = lows[idx], highs[idx]
                        break
                if np.isnan(ob_low):
                    max_idx = start_search + int(np.argmax(highs[start_search : i + 1]))
                    ob_low, ob_high = lows[max_idx], highs[max_idx]
                new_bearish_ob = (ob_low, ob_high)

            if prev_bearish_ob is not None and closes[i] > prev_bearish_ob[1]:
                has_bullish_fvg = i >= last_roll_idx + 2 and highs[i - 2] < lows[i]
                if is_vol_spike[i] and has_bullish_fvg and cisd_time_valid[i]:
                    cisd_bullish_arr[i] = True
                    ob_low = ob_high = np.nan
                    for idx in range(i, max(last_roll_idx - 1, i - 5), -1):
                        if idx >= 0 and closes[idx] < opens[idx]:
                            ob_low, ob_high = lows[idx], highs[idx]
                            break
                    if not np.isnan(ob_low):
                        new_bullish_ob = (ob_low, ob_high)

            if prev_bullish_ob is not None and closes[i] < prev_bullish_ob[0]:
                has_bearish_fvg = i >= last_roll_idx + 2 and lows[i - 2] > highs[i]
                if is_vol_spike[i] and has_bearish_fvg and cisd_time_valid[i]:
                    cisd_bearish_arr[i] = True
                    ob_low = ob_high = np.nan
                    for idx in range(i, max(last_roll_idx - 1, i - 5), -1):
                        if idx >= 0 and closes[idx] > opens[idx]:
                            ob_low, ob_high = lows[idx], highs[idx]
                            break
                    if not np.isnan(ob_low):
                        new_bearish_ob = (ob_low, ob_high)

            if new_bullish_ob is not None:
                last_bullish_ob = new_bullish_ob
            elif last_bullish_ob is not None and lows[i] < last_bullish_ob[0]:
                last_bullish_ob = None

            if new_bearish_ob is not None:
                last_bearish_ob = new_bearish_ob
            elif last_bearish_ob is not None and highs[i] > last_bearish_ob[1]:
                last_bearish_ob = None

            if last_bullish_ob is not None:
                bullish_ob_low_arr[i], bullish_ob_high_arr[i] = last_bullish_ob
            if last_bearish_ob is not None:
                bearish_ob_low_arr[i], bearish_ob_high_arr[i] = last_bearish_ob

        df_l["sweep_low"] = sweep_low_arr
        df_l["sweep_high"] = sweep_high_arr
        df_l["mss_bullish"] = mss_bullish_arr
        df_l["mss_bearish"] = mss_bearish_arr
        df_l["bullish_ob_low"] = bullish_ob_low_arr
        df_l["bullish_ob_high"] = bullish_ob_high_arr
        df_l["bearish_ob_low"] = bearish_ob_low_arr
        df_l["bearish_ob_high"] = bearish_ob_high_arr
        df_l["bullish_fvg_low"] = bullish_fvg_low_arr
        df_l["bullish_fvg_high"] = bullish_fvg_high_arr
        df_l["bearish_fvg_low"] = bearish_fvg_low_arr
        df_l["bearish_fvg_high"] = bearish_fvg_high_arr
        df_l["cisd_bullish"] = cisd_bullish_arr
        df_l["cisd_bearish"] = cisd_bearish_arr
        df_l["confirmed_sh_1m"] = confirmed_sh_arr
        df_l["confirmed_sl_1m"] = confirmed_sl_arr
        df_l["leg_high_1m"] = leg_high_arr
        df_l["leg_low_1m"] = leg_low_arr
        df_l["ref_close_ltf"] = closes
        return df_l

    def process_1m_signals(
        self, df_1m: pd.DataFrame, df_5m_processed: pd.DataFrame
    ) -> pd.DataFrame:
        """向後相容別名。"""
        return self.process_ltf_signals(
            df_1m, df_5m_processed, htf_minutes=self.htf_minutes, ltf_minutes=self.ltf_minutes
        )

    @staticmethod
    def build_1m_execution_frame(
        df_1m: pd.DataFrame,
        df_ltf_processed: pd.DataFrame,
        ltf_minutes: int = 5,
        skip_session_end: bool = True,
    ) -> pd.DataFrame:
        """將已收盤 LTF（如 5M）訊號投影至對應最後一根 1M K 棒，供 Backtester 以真實 1M OHLC 逐棒撮合。"""
        base = df_1m[["ts", "open", "high", "low", "close", "volume"]].copy()
        base["ts"] = pd.to_datetime(base["ts"])
        base = base.sort_values("ts").reset_index(drop=True)

        sig_cols = [
            "trend_5m",
            "is_volatile",
            "sweep_low",
            "sweep_high",
            "mss_bullish",
            "mss_bearish",
            "cisd_bullish",
            "cisd_bearish",
            "bullish_ob_low",
            "bullish_ob_high",
            "leg_low_1m",
            "confirmed_sl_1m",
            "bearish_ob_high",
            "bearish_ob_low",
            "leg_high_1m",
            "confirmed_sh_1m",
            "ref_close_ltf",
        ]
        if df_ltf_processed is None or df_ltf_processed.empty:
            for c in ["sweep_low", "sweep_high", "mss_bullish", "mss_bearish", "cisd_bullish", "cisd_bearish"]:
                base[c] = False
            base["trend_5m"] = "NONE"
            base["is_volatile"] = False
            return base

        key_col = "last_1m_ts" if "last_1m_ts" in df_ltf_processed.columns else "ts"
        avail_cols = [c for c in sig_cols if c in df_ltf_processed.columns]
        proj = df_ltf_processed[[key_col] + avail_cols].rename(columns={key_col: "ts"}).copy()
        proj["ts"] = pd.to_datetime(proj["ts"])
        proj = proj.drop_duplicates(subset=["ts"], keep="last")

        out = base.merge(proj, on="ts", how="left")
        for bcol in ["sweep_low", "sweep_high", "mss_bullish", "mss_bearish", "cisd_bullish", "cisd_bearish"]:
            out[bcol] = out[bcol].fillna(False).astype(bool)
        out["trend_5m"] = out["trend_5m"].fillna("NONE")
        out["is_volatile"] = out["is_volatile"].fillna(False).astype(bool)

        if skip_session_end and len(out) > 0:
            next_gap = out["ts"].shift(-1) - out["ts"]
            gap_block = next_gap.gt(pd.Timedelta(minutes=15)).fillna(True)
            hm = out["ts"].dt.hour * 60 + out["ts"].dt.minute
            win = max(1, int(ltf_minutes))
            cal_block = ((13 * 60 + 45 - win <= hm) & (hm < 13 * 60 + 45)) | (
                (5 * 60 - win <= hm) & (hm < 5 * 60)
            )
            out.loc[gap_block | cal_block, "is_volatile"] = False

        return out
