import datetime
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from smc_trader.backtester import Backtester
from smc_trader.config import (
    DATA_CACHE_DIR,
    DEFAULT_PRESET,
    get_preset_config,
    normalize_preset_name,
    resolve_commission_for_contract,
    resolve_point_value_for_contract,
)
from smc_trader.data_provider import normalize_1m_timestamps, resample_timeframe
from smc_trader.smc_detector import SMCDetector

_LOG_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*\|\s*([A-Z]+)\s*\|\s*(.*)$"
)
_STARTUP_RE = re.compile(
    r"preset=([a-zA-Z0-9_]+).*?contract=([A-Z0-9]+)"
)
_TRIGGER_NEW_RE = re.compile(
    r"\[([A-Z0-9]+)\s+(市價|限價)下單觸發\s*\|\s*([a-zA-Z0-9_]+)\]\s*發起\s*(\d+)\s*口\s*(LONG|SHORT)\s*委託\s*\|\s*(?:市價|限價):\s*(-?\d+(?:\.\d+)?),\s*SL:\s*(-?\d+(?:\.\d+)?),\s*(?:TP1|TP):\s*(-?\d+(?:\.\d+)?)"
)
_TRIGGER_LEGACY_RE = re.compile(
    r"\[Shioaji[^\]]*下單觸發\]\s*自動發起\s*(\d+)\s*口[^A-Za-z]*(LONG|SHORT)\s*委託\s*\|\s*(市價|限價):\s*(-?\d+(?:\.\d+)?),\s*SL:\s*(-?\d+(?:\.\d+)?),\s*(?:TP1|TP):\s*(-?\d+(?:\.\d+)?)"
)
_DEAL_RE = re.compile(
    r"\[成交回報\]\s*Action:\s*(Buy|Sell),\s*價格:\s*(-?\d+(?:\.\d+)?),\s*口數:\s*(\d+)"
)
_CLOSE_SEND_RE = re.compile(
    r"平倉委託已送出[^\n]*\(原因:\s*(.+)\)$"
)
_BAL_UPDATE_RE = re.compile(
    r"餘額更新:\s*[+\-0-9,]+\s*->\s*[+\-0-9,]+\s*NTD\s*\(本次\s*([+\-0-9,]+)\)"
)
_SETTLE_REPORT_RE = re.compile(
    r"平倉戰報\s*\((.+)\):\s*([+\-0-9,]+)\s*NTD"
)
_BAR_CLOSE_RE = re.compile(
    r"^\[(\d{2}:\d{2}:\d{2})\]\s*\d+M\s*收盤:\s*(-?\d+(?:\.\d+)?)\s*\|\s*大結構\s*\(\d+M\):\s*([A-Z]+)"
)
_SIGNAL_LINE_RE = re.compile(r"即時信號\s*:\s*(.+)$")
_FILTER_LINE_RE = re.compile(r"\[訊號過濾\]\s*(.+)$")
_NEW_1M_RE = re.compile(r"\[開始新\s*1M\s*K\s*線\]\s*(\d{2}:\d{2}:\d{2})")


@dataclass
class LiveSignalEvent:
    log_ts: datetime.datetime
    bar_ts: datetime.datetime
    close_price: float
    htf_trend: str
    signal_text: str = "無特殊信號"
    filter_reason: Optional[str] = None


@dataclass
class LiveExitLeg:
    close_send_ts: datetime.datetime
    stage_label: str
    reason: str
    target_price: Optional[float] = None
    fills: List[Tuple[float, int]] = field(default_factory=list)
    reported_pnl_ntd: Optional[float] = None
    leg_pnl_ntd: Optional[float] = None

    @property
    def filled_lots(self) -> int:
        return sum(q for _, q in self.fills)

    @property
    def avg_fill_price(self) -> Optional[float]:
        tot_q = self.filled_lots
        if tot_q <= 0:
            return None
        return sum(p * q for p, q in self.fills) / tot_q

    def exit_slippage(self, direction: str) -> Optional[float]:
        """有號不利出場滑價：多單 Sell 以 ref-fill，空單 Buy 以 fill-ref。"""
        avg_px = self.avg_fill_price
        if avg_px is None or self.target_price is None:
            return None
        return (self.target_price - avg_px) if direction == "LONG" else (avg_px - self.target_price)


@dataclass
class LiveTradeRecord:
    trigger_ts: datetime.datetime
    direction: str
    order_mode: str
    lots: int
    entry_ref_price: float
    sl_price: float
    tp_price: float
    contract_code: str = ""
    preset: str = ""
    entry_fills: List[Tuple[float, int]] = field(default_factory=list)
    legs: List[LiveExitLeg] = field(default_factory=list)
    total_reported_pnl_ntd: Optional[float] = None

    @property
    def entry_filled_lots(self) -> int:
        return sum(q for _, q in self.entry_fills)

    @property
    def entry_avg_price(self) -> Optional[float]:
        tot_q = self.entry_filled_lots
        if tot_q <= 0:
            return None
        return sum(p * q for p, q in self.entry_fills) / tot_q

    @property
    def entry_slippage(self) -> Optional[float]:
        """有號不利進場滑價：LONG Buy 為 fill-ref，SHORT Sell 為 ref-fill。"""
        avg_px = self.entry_avg_price
        if avg_px is None:
            return None
        return (avg_px - self.entry_ref_price) if self.direction == "LONG" else (self.entry_ref_price - avg_px)

    @property
    def realized_pnl_ntd(self) -> float:
        if self.total_reported_pnl_ntd is not None:
            return float(self.total_reported_pnl_ntd)
        leg_vals = [
            leg.leg_pnl_ntd if leg.leg_pnl_ntd is not None else leg.reported_pnl_ntd
            for leg in self.legs
        ]
        vals = [v for v in leg_vals if v is not None]
        return float(sum(vals)) if vals else 0.0


@dataclass
class ParsedMonitorLog:
    preset: Optional[str] = None
    contract_code: Optional[str] = None
    signals: List[LiveSignalEvent] = field(default_factory=list)
    trades: List[LiveTradeRecord] = field(default_factory=list)
    uptime_windows: List[Tuple[datetime.datetime, datetime.datetime]] = field(default_factory=list)
    first_ts: Optional[datetime.datetime] = None
    last_ts: Optional[datetime.datetime] = None


def _parse_int_money(raw: str) -> float:
    return float(raw.replace(",", "").strip())


def _combine_log_date_and_bar_hms(
    log_dt: datetime.datetime, hms_str: str
) -> datetime.datetime:
    t = datetime.datetime.strptime(hms_str, "%H:%M:%S").time()
    cand = datetime.datetime.combine(log_dt.date(), t)
    # 若日誌剛跨午夜 (00:00:01) 而 K 棒為前日 (23:59:00)，往回調整一天
    if (cand - log_dt).total_seconds() > 3600:
        cand -= datetime.timedelta(days=1)
    return cand


def _infer_stage_label(reason: str) -> str:
    if "SL1" in reason:
        return "SL1"
    if "SL2" in reason:
        return "SL2"
    if "TP1" in reason:
        return "TP1"
    if "SL" in reason or "停損" in reason:
        return "SL"
    if "TP" in reason or "停利" in reason:
        return "TP"
    if "保本" in reason:
        return "BE"
    if "反手" in reason or "反向" in reason:
        return "REV"
    return "FINAL"


def parse_monitor_log_lines(lines: List[str]) -> ParsedMonitorLog:
    """解析 LiveMonitor（含新版 MTF 與舊版 5M/1M 格式）日誌文字行，萃取訊號、委託、加權成交與滑價。"""
    parsed = ParsedMonitorLog()
    active_trade: Optional[LiveTradeRecord] = None
    active_close_leg: Optional[LiveExitLeg] = None
    last_bar_event: Optional[LiveSignalEvent] = None
    last_delta_pnl: Optional[float] = None
    cur_win_start: Optional[datetime.datetime] = None
    cur_win_end: Optional[datetime.datetime] = None
    awaiting_initial_restart = False

    def _close_uptime_window() -> None:
        nonlocal cur_win_start, cur_win_end
        if cur_win_start is not None and cur_win_end is not None:
            parsed.uptime_windows.append((cur_win_start, cur_win_end))
        cur_win_start = None
        cur_win_end = None

    for raw in lines:
        line = raw.rstrip("\r\n")
        m = _LOG_LINE_RE.match(line)
        if not m:
            continue
        ts_str, _, msg = m.groups()
        log_dt = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
        if parsed.first_ts is None:
            parsed.first_ts = log_dt
        parsed.last_ts = log_dt

        if "SMC Monitor Logger 啟動" in msg:
            _close_uptime_window()
            awaiting_initial_restart = True
            active_close_leg = None
            last_delta_pnl = None
            continue

        m_start = _STARTUP_RE.search(msg)
        if m_start:
            parsed.preset = normalize_preset_name(m_start.group(1))
            parsed.contract_code = m_start.group(2).upper()
            continue

        if "開始接收即時報價" in msg or _NEW_1M_RE.search(msg):
            if cur_win_start is None:
                cur_win_start = log_dt
            cur_win_end = log_dt
            awaiting_initial_restart = False

        if not awaiting_initial_restart and cur_win_start is not None:
            cur_win_end = log_dt

        m_bar = _BAR_CLOSE_RE.match(msg)
        if m_bar:
            hms, close_s, trend = m_bar.groups()
            bar_dt = _combine_log_date_and_bar_hms(log_dt, hms)
            ev = LiveSignalEvent(
                log_ts=log_dt,
                bar_ts=bar_dt,
                close_price=float(close_s),
                htf_trend=trend,
            )
            parsed.signals.append(ev)
            last_bar_event = ev
            continue

        m_sig = _SIGNAL_LINE_RE.search(msg)
        if m_sig and last_bar_event is not None:
            last_bar_event.signal_text = m_sig.group(1).strip()
            continue

        m_flt = _FILTER_LINE_RE.search(msg)
        if m_flt and last_bar_event is not None:
            last_bar_event.filter_reason = m_flt.group(1).strip()
            continue

        m_trig_new = _TRIGGER_NEW_RE.search(msg)
        if m_trig_new:
            c_code, mode_zh, p_name, lots_s, direction, ref_s, sl_s, tp_s = m_trig_new.groups()
            active_trade = LiveTradeRecord(
                trigger_ts=log_dt,
                direction=direction,
                order_mode="LMT" if mode_zh == "限價" else "MKT",
                lots=int(lots_s),
                entry_ref_price=float(ref_s),
                sl_price=float(sl_s),
                tp_price=float(tp_s),
                contract_code=c_code.upper(),
                preset=p_name.lower(),
            )
            parsed.trades.append(active_trade)
            active_close_leg = None
            last_delta_pnl = None
            continue

        m_trig_leg = _TRIGGER_LEGACY_RE.search(msg)
        if m_trig_leg:
            lots_s, direction, mode_zh, ref_s, sl_s, tp_s = m_trig_leg.groups()
            active_trade = LiveTradeRecord(
                trigger_ts=log_dt,
                direction=direction,
                order_mode="LMT" if mode_zh == "限價" else "MKT",
                lots=int(lots_s),
                entry_ref_price=float(ref_s),
                sl_price=float(sl_s),
                tp_price=float(tp_s),
            )
            parsed.trades.append(active_trade)
            active_close_leg = None
            last_delta_pnl = None
            continue

        m_close = _CLOSE_SEND_RE.search(msg)
        if m_close and active_trade is not None:
            reason = m_close.group(1).strip()
            stage_label = _infer_stage_label(reason)
            target_px: Optional[float] = None
            if stage_label in ("SL", "SL1"):
                target_px = active_trade.sl_price
            elif stage_label in ("TP", "TP1"):
                target_px = active_trade.tp_price
            elif stage_label == "BE":
                target_px = active_trade.entry_avg_price or active_trade.entry_ref_price
            active_close_leg = LiveExitLeg(
                close_send_ts=log_dt,
                stage_label=stage_label,
                reason=reason,
                target_price=target_px,
            )
            active_trade.legs.append(active_close_leg)
            continue

        m_deal = _DEAL_RE.search(msg)
        if m_deal and active_trade is not None:
            act, px_s, qty_s = m_deal.groups()
            px, qty = float(px_s), int(qty_s)
            entry_act = "Buy" if active_trade.direction == "LONG" else "Sell"
            if act == entry_act:
                active_trade.entry_fills.append((px, qty))
            else:
                if active_close_leg is None:
                    active_close_leg = LiveExitLeg(
                        close_send_ts=log_dt,
                        stage_label="FINAL",
                        reason="平倉成交",
                        target_price=None,
                    )
                    active_trade.legs.append(active_close_leg)
                active_close_leg.fills.append((px, qty))
            continue

        m_bal = _BAL_UPDATE_RE.search(msg)
        if m_bal:
            last_delta_pnl = _parse_int_money(m_bal.group(1))
            continue

        m_settle = _SETTLE_REPORT_RE.search(msg)
        if m_settle and active_trade is not None:
            kind, pnl_s = m_settle.groups()
            rep_pnl = _parse_int_money(pnl_s)
            if active_close_leg is not None:
                active_close_leg.reported_pnl_ntd = rep_pnl
                active_close_leg.leg_pnl_ntd = (
                    last_delta_pnl if last_delta_pnl is not None else rep_pnl
                )
            if "最終" in kind or "停損出場" in kind:
                active_trade.total_reported_pnl_ntd = rep_pnl
                active_trade = None
                active_close_leg = None
            elif "部分停利" in kind or "SL1" in kind:
                active_close_leg = None
            last_delta_pnl = None

    _close_uptime_window()
    return parsed


def parse_monitor_log_file(log_path: str) -> ParsedMonitorLog:
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        return parse_monitor_log_lines(f.readlines())


def resolve_default_csv_for_reconcile(
    preset: str, contract_code: str, explicit_csv: Optional[str] = None
) -> str:
    if explicit_csv:
        if not os.path.exists(explicit_csv):
            raise FileNotFoundError(f"找不到指定的 CSV 檔案: {explicit_csv}")
        return explicit_csv

    c_upper = contract_code.strip().upper()
    p_norm = normalize_preset_name(preset)
    candidates = [
        os.path.join(DATA_CACHE_DIR, f"shioaji_{c_upper}_{p_norm}_latest.csv"),
        os.path.join(DATA_CACHE_DIR, f"shioaji_{c_upper}_latest.csv"),
        os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_latest.csv"),
        os.path.join(DATA_CACHE_DIR, "shioaji_TXFR1_2025-01-01_2026-11-26.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"找不到可用的歷史 CSV 快取（已嘗試: {candidates}）")


def _summarize_backtest_parents(
    trades: List[Dict[str, Any]],
    uptime_windows: List[Tuple[datetime.datetime, datetime.datetime]],
    fallback_start: Optional[datetime.datetime],
    fallback_end: Optional[datetime.datetime],
) -> List[Dict[str, Any]]:
    if not trades:
        return []
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for leg in trades:
        pid = int(leg["position_id"])
        grouped.setdefault(pid, []).append(leg)

    parents: List[Dict[str, Any]] = []
    for pid, legs in sorted(grouped.items()):
        entry_ts = pd.Timestamp(legs[0]["entry_time"]).to_pydatetime().replace(tzinfo=None)
        in_window = False
        if uptime_windows:
            for ws, we in uptime_windows:
                if (ws - datetime.timedelta(minutes=5)) <= entry_ts <= (we + datetime.timedelta(minutes=1)):
                    in_window = True
                    break
        elif fallback_start is not None and fallback_end is not None:
            in_window = (
                (fallback_start - datetime.timedelta(minutes=5))
                <= entry_ts
                <= (fallback_end + datetime.timedelta(minutes=1))
            )
        else:
            in_window = True
        if not in_window:
            continue

        parents.append({
            "position_id": pid,
            "direction": legs[0]["direction"],
            "entry_time": entry_ts,
            "entry_price": float(legs[0]["entry_price"]),
            "exit_time": pd.Timestamp(legs[-1]["exit_time"]).to_pydatetime().replace(tzinfo=None),
            "exit_types": "+".join(str(l["exit_type"]) for l in legs),
            "exit_prices": [float(l["exit_price"]) for l in legs],
            "pnl_ntd": float(sum(float(l["pnl"]) for l in legs)),
            "trading_cost_ntd": float(sum(float(l["trading_cost"]) for l in legs)),
            "legs": legs,
        })
    return parents


def reconcile_live_vs_backtest(
    log_path: str,
    csv_path: Optional[str] = None,
    preset: Optional[str] = None,
    contract_code: Optional[str] = None,
    match_tolerance_minutes: float = 5.0,
) -> Dict[str, Any]:
    """解析 Shioaji 實盤（模擬）日誌並重播同區間 Backtester 逐筆對帳與拆解滑價歸因。"""
    parsed = parse_monitor_log_file(log_path)
    eff_preset = normalize_preset_name(preset or parsed.preset or DEFAULT_PRESET)
    eff_contract = (contract_code or parsed.contract_code or "TMFR1").strip().upper()
    resolved_csv = resolve_default_csv_for_reconcile(eff_preset, eff_contract, explicit_csv=csv_path)

    pcfg = get_preset_config(eff_preset)
    htf_min = int(pcfg["htf_minutes"])
    ltf_min = int(pcfg["ltf_minutes"])
    point_value = resolve_point_value_for_contract(eff_contract)
    commission = resolve_commission_for_contract(eff_contract)

    df_1m = normalize_1m_timestamps(pd.read_csv(resolved_csv))
    df_htf = resample_timeframe(df_1m, minutes=htf_min, include_last_1m_ts=True)
    df_ltf = resample_timeframe(df_1m, minutes=ltf_min, include_last_1m_ts=True)

    detector = SMCDetector(
        swing_window_htf=pcfg["swing_window_htf"],
        swing_window_ltf=pcfg["swing_window_ltf"],
        htf_minutes=htf_min,
        ltf_minutes=ltf_min,
        volume_ma_period=pcfg["volume_ma_period"],
        volume_mult=pcfg["volume_mult"],
        atr_period=pcfg["atr_period"],
        atr_ma_period=pcfg["atr_ma_period"],
        atr_mult=pcfg["atr_mult"],
        htf_buffer_scale_mode=pcfg["htf_buffer_scale_mode"],
        pullback_buffer_atr_mult=pcfg["htf_buffer_atr_mult"],
        htf_buffer_min_pct=pcfg["htf_buffer_min_pct"],
        htf_buffer_max_pct=pcfg["htf_buffer_max_pct"],
        pullback_buffer_min=pcfg["htf_buffer_min_pts"],
        pullback_buffer_max=pcfg["htf_buffer_max_pts"],
        cisd_time_filter=pcfg["cisd_time_filter"],
    )
    df_htf_proc = detector.process_htf_structure(df_htf, htf_minutes=htf_min)
    df_ltf_proc = detector.process_ltf_signals(df_ltf, df_htf_proc, htf_minutes=htf_min, ltf_minutes=ltf_min)
    df_exec = detector.build_1m_execution_frame(
        df_1m, df_ltf_proc, ltf_minutes=ltf_min, skip_session_end=pcfg["skip_session_end"]
    )

    bt = Backtester(
        preset=eff_preset,
        htf_minutes=htf_min,
        ltf_minutes=ltf_min,
        point_value=point_value,
        commission=commission,
        intrabar_path="ohlc",
    )
    bt_trades, _ = bt.run(df_exec)
    bt_parents = _summarize_backtest_parents(
        bt_trades, parsed.uptime_windows, parsed.first_ts, parsed.last_ts
    )

    # Greedy 1-to-1 matching within +-match_tolerance_minutes and identical direction
    tol_sec = match_tolerance_minutes * 60.0
    used_bt: set = set()
    matched_pairs: List[Tuple[LiveTradeRecord, Dict[str, Any]]] = []
    live_only: List[LiveTradeRecord] = []

    for lt in parsed.trades:
        best_idx = None
        best_dt = float("inf")
        for idx, bp in enumerate(bt_parents):
            if idx in used_bt or bp["direction"] != lt.direction:
                continue
            dt_sec = abs((lt.trigger_ts - bp["entry_time"]).total_seconds())
            if dt_sec <= tol_sec and dt_sec < best_dt:
                best_dt = dt_sec
                best_idx = idx
        if best_idx is not None:
            used_bt.add(best_idx)
            matched_pairs.append((lt, bt_parents[best_idx]))
        else:
            live_only.append(lt)

    backtest_only = [bp for idx, bp in enumerate(bt_parents) if idx not in used_bt]

    # 針對 Live-only 交易補充歸因：檢查該時刻回測偵測器是否也產生同向訊號、是否因回測尚有前置留倉部位未平而略過
    all_bt_parents = _summarize_backtest_parents(bt_trades, [], None, None)
    csv_max_dt = pd.Timestamp(df_1m["ts"].iloc[-1]).to_pydatetime().replace(tzinfo=None)
    exec_ts = pd.to_datetime(df_exec["ts"]).dt.tz_localize(None)
    matched_bt_ids = {id(lt): bp for lt, bp in matched_pairs}
    live_annotations: Dict[int, str] = {}
    for lt in parsed.trades:
        if id(lt) in matched_bt_ids:
            continue
        if lt.trigger_ts > csv_max_dt + datetime.timedelta(minutes=ltf_min):
            live_annotations[id(lt)] = f"Live-only（發生於 CSV 最後時間 {csv_max_dt} 之後）"
            continue
        # Look for detector signal within +-5 min
        w_mask = (exec_ts >= lt.trigger_ts - datetime.timedelta(minutes=5)) & (
            exec_ts <= lt.trigger_ts + datetime.timedelta(minutes=1)
        )
        sig_col = "BEARISH" if lt.direction == "SHORT" else "BULLISH"
        ltf_cols = (
            ("sweep_high", "mss_bearish", "cisd_bearish")
            if lt.direction == "SHORT"
            else ("sweep_low", "mss_bullish", "cisd_bullish")
        )
        sub_ex = df_exec.loc[w_mask]
        sig_fired = bool(
            (
                (sub_ex["trend_5m"] == sig_col)
                & (sub_ex[ltf_cols[0]] | sub_ex[ltf_cols[1]] | sub_ex[ltf_cols[2]])
            ).any()
        )
        blocking_bt = [
            bp
            for bp in all_bt_parents
            if bp["entry_time"] < lt.trigger_ts <= bp["exit_time"]
            and bp["direction"] == lt.direction
        ]
        if sig_fired and blocking_bt:
            b = blocking_bt[0]
            live_annotations[id(lt)] = (
                f"訊號 100% 一致，回測因尚持前置同向倉 BT#{b['position_id']} ({b['entry_time']}→{b['exit_time']}) 而略過開新倉"
            )
        elif sig_fired:
            live_annotations[id(lt)] = "訊號已觸發，但遭進場窗／波動／持倉條件略過"
        else:
            live_annotations[id(lt)] = "Live-only（同區間 CSV 未產生同向訊號）"

    live_total_pnl = sum(t.realized_pnl_ntd for t in parsed.trades)
    bt_total_pnl = sum(bp["pnl_ntd"] for bp in bt_parents)
    matched_live_pnl = sum(lt.realized_pnl_ntd for lt, _ in matched_pairs)
    matched_bt_pnl = sum(bp["pnl_ntd"] for _, bp in matched_pairs)

    entry_slips = [t.entry_slippage for t in parsed.trades if t.entry_slippage is not None]
    sl1_slips = [
        leg.exit_slippage(t.direction)
        for t in parsed.trades
        for leg in t.legs
        if leg.stage_label in ("SL1", "SL") and leg.exit_slippage(t.direction) is not None
    ]

    return {
        "log_path": os.path.abspath(log_path),
        "csv_path": os.path.abspath(resolved_csv),
        "preset": eff_preset,
        "contract_code": eff_contract,
        "point_value": point_value,
        "commission": commission,
        "csv_min_ts": str(df_1m["ts"].iloc[0]),
        "csv_max_ts": str(df_1m["ts"].iloc[-1]),
        "parsed": parsed,
        "bt_parents": bt_parents,
        "matched_pairs": matched_pairs,
        "live_only": live_only,
        "backtest_only": backtest_only,
        "live_annotations": live_annotations,
        "live_total_pnl": live_total_pnl,
        "bt_total_pnl": bt_total_pnl,
        "matched_slippage_and_path_diff": matched_live_pnl - matched_bt_pnl,
        "unmatched_signal_diff": (live_total_pnl - matched_live_pnl) - (bt_total_pnl - matched_bt_pnl),
        "entry_slippages": entry_slips,
        "sl_exit_slippages": sl1_slips,
    }


def format_reconcile_markdown(res: Dict[str, Any]) -> str:
    parsed: ParsedMonitorLog = res["parsed"]
    lines: List[str] = [
        "# 實盤（模擬）日誌 vs 同區間回測逐筆對帳報告",
        "",
        f"- **日誌來源**: `{res['log_path']}`",
        f"- **K 線來源**: `{res['csv_path']}` (`{res['csv_min_ts']} ~ {res['csv_max_ts']}`)",
        f"- **策略 / 合約**: `{res['preset']}` / `{res['contract_code']}` (`{res['point_value']:.0f} NTD/點`, 單邊手續費 `{res['commission']:.0f} NTD`)",
        f"- **監控線上時段數**: `{len(parsed.uptime_windows)}` 段",
        "",
        "## 1. 對帳總覽與損益差異歸因",
        "",
        "| 項目 | 數值 |",
        "| :--- | :--- |",
        f"| **配對成功 (Match)** | `{len(res['matched_pairs'])}` 筆 |",
        f"| **僅實盤出現 (Live-only)** | `{len(res['live_only'])}` 筆 |",
        f"| **僅回測出現 (Backtest-only)** | `{len(res['backtest_only'])}` 筆 |",
        f"| **實盤總損益** | `{res['live_total_pnl']:+,.0f} NTD` |",
        f"| **同區間回測總損益 (`ohlc`, 含預設 2pt 單邊滑價)** | `{res['bt_total_pnl']:+,.0f} NTD` |",
        f"| **總損益差額 (Live - Backtest)** | `{res['live_total_pnl'] - res['bt_total_pnl']:+,.0f} NTD` |",
        f"| └─ 已配對單之「實測滑價／即時成交路徑差」 | `{res['matched_slippage_and_path_diff']:+,.0f} NTD` |",
        f"| └─ 未配對訊號差 (`Live-only - Backtest-only`) | `{res['unmatched_signal_diff']:+,.0f} NTD` |",
        "",
    ]

    if res["entry_slippages"] or res["sl_exit_slippages"]:
        lines.append("## 2. 實測滑價統計（有號不利滑價點數）")
        lines.append("")
        if res["entry_slippages"]:
            avg_e = sum(res["entry_slippages"]) / len(res["entry_slippages"])
            lines.append(
                f"- **進場委託實測滑價**（相對下單參考價，`n={len(res['entry_slippages'])}`）：平均 **`{avg_e:+.2f} 點`**（{res['entry_slippages']}）"
            )
        if res["sl_exit_slippages"]:
            avg_s = sum(res["sl_exit_slippages"]) / len(res["sl_exit_slippages"])
            lines.append(
                f"- **止損平倉實測滑價**（相對預設 SL，`n={len(res['sl_exit_slippages'])}`）：平均 **`{avg_s:+.2f} 點`**（{res['sl_exit_slippages']}）"
            )
        lines.append("")

    lines.append("## 3. 逐筆實盤交易明細與比對")
    lines.append("")
    if not parsed.trades:
        lines.append("（本份日誌區間內無成交交易）")
    else:
        bt_by_pair = {id(lt): bp for lt, bp in res["matched_pairs"]}
        live_ann = res.get("live_annotations", {})
        for idx, lt in enumerate(parsed.trades, 1):
            e_avg = lt.entry_avg_price
            e_slip = lt.entry_slippage
            bp = bt_by_pair.get(id(lt))
            match_tag = (
                f"Matched BT#{bp['position_id']} @ {bp['entry_price']:.1f} (BT PnL `{bp['pnl_ntd']:+,.0f}`)"
                if bp is not None
                else live_ann.get(id(lt), "Live-only（回測未觸發）")
            )
            lines.append(
                f"### 交易 #{idx}: `{lt.trigger_ts}` | `{lt.direction}` {lt.lots} 口 ({lt.order_mode}) — {match_tag}"
            )
            e_slip_str = f"{e_slip:+.1f} 點" if e_slip is not None else "N/A"
            e_avg_str = f"{e_avg:.1f}" if e_avg is not None else "N/A"
            lines.append(
                f"- 進場：委託參考 `{lt.entry_ref_price:.1f}` → 實測均價 `{e_avg_str}`（不利滑價 `{e_slip_str}`），設定 SL `{lt.sl_price:.1f}` / TP `{lt.tp_price:.1f}`"
            )
            for l_i, leg in enumerate(lt.legs, 1):
                ex_avg = leg.avg_fill_price
                ex_slip = leg.exit_slippage(lt.direction)
                ex_avg_str = f"{ex_avg:.1f}" if ex_avg is not None else "N/A"
                target_str = f"{leg.target_price:.1f}" if leg.target_price is not None else "未紀錄"
                slip_str = f"{ex_slip:+.1f} 點" if ex_slip is not None else "N/A"
                pnl_val = leg.leg_pnl_ntd if leg.leg_pnl_ntd is not None else leg.reported_pnl_ntd
                pnl_str = f"{pnl_val:+,.0f} NTD" if pnl_val is not None else "N/A"
                lines.append(
                    f"  - 出場腿 {l_i} [`{leg.stage_label}`]: {leg.close_send_ts} | 目標價 `{target_str}` → 實測 `{ex_avg_str}`（不利滑價 `{slip_str}`）| 淨損益 `{pnl_str}` | {leg.reason}"
                )
            lines.append(f"- **本單實盤累計淨損益**: `{lt.realized_pnl_ntd:+,.0f} NTD`")
            lines.append("")

    if res["backtest_only"]:
        lines.append("## 4. 僅回測觸發交易 (Backtest-only)")
        lines.append("")
        for bp in res["backtest_only"]:
            lines.append(
                f"- BT#{bp['position_id']} `{bp['entry_time']}` `{bp['direction']}` @ `{bp['entry_price']:.1f}` → `{bp['exit_types']}` | `{bp['pnl_ntd']:+,.0f} NTD`"
            )
        lines.append("")

    return "\n".join(lines)
