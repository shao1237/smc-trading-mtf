from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class EngineRuleConfig:
    """純函式策略狀態機共用組態（不含 I/O 與誌記邏輯）。"""

    htf_minutes: int = 30
    ltf_minutes: int = 5
    entry_mode: str = "market"
    sl_mode: str = "two_stage"
    tp_mode: str = "single"
    isq_mode: bool = False
    time_filter: bool = False
    skip_session_end: bool = True
    min_signal_level: int = 1
    isq_start_sec: int = 13 * 3600 + 30 * 60
    isq_end_sec: int = 13 * 3600 + 45 * 60
    entry_start_sec: int = 9 * 3600
    entry_end_sec: int = 11 * 3600
    entry_window_start: str = "09:00"
    entry_window_end: str = "11:00"
    intraday_exit_start: str = "13:30"
    intraday_exit_end: str = "13:45"


def stop_hit(direction: str, level: float, price: float) -> bool:
    """單一價位是否觸發止損價（LONG <= level / SHORT >= level）。"""
    return price <= level if direction == "LONG" else price >= level


def target_hit(direction: str, level: float, price: float) -> bool:
    """單一價位是否觸發停利價（LONG >= level / SHORT <= level）。"""
    return price >= level if direction == "LONG" else price <= level


def stop_hit_range(direction: str, level: float, high: float, low: float) -> bool:
    """區間 (high, low) 是否觸發止損價（供 1M/5M OHLC 與 Tick 即時比對）。"""
    return stop_hit(direction, level, low if direction == "LONG" else high)


def target_hit_range(direction: str, level: float, high: float, low: float) -> bool:
    """區間 (high, low) 是否觸發停利價（供 1M/5M OHLC 與 Tick 即時比對）。"""
    return target_hit(direction, level, high if direction == "LONG" else low)


def runner_reverse_flags(
    cisd_bull: bool,
    cisd_bear: bool,
    mss_bull: bool,
    mss_bear: bool,
    sweep_low: bool,
    sweep_high: bool,
) -> Tuple[bool, bool]:
    """不看 HTF 趨勢的 LTF 多/空反轉旗標 (is_bullish_any, is_bearish_any)，用於 TP1 後 Runner 出場。"""
    is_bullish_any = bool(mss_bull or cisd_bull or sweep_low)
    is_bearish_any = bool(mss_bear or cisd_bear or sweep_high)
    return is_bullish_any, is_bearish_any


def aligned_entry_signal(
    trend: str,
    cisd_bull: bool,
    cisd_bear: bool,
    mss_bull: bool,
    mss_bear: bool,
    sweep_low: bool,
    sweep_high: bool,
) -> Tuple[Optional[str], int]:
    """依 Backtester 語意決定 HTF 趨勢對齊後的實際進場方向與星級。

    同一根 K 棒若同時出現多空訊號（如外側 Sweep），只採納與 HTF trend 同向的那一側，
    避免實盤顯示排序先挑錯邊而被誤擋。
    """
    is_bullish_any, is_bearish_any = runner_reverse_flags(
        cisd_bull, cisd_bear, mss_bull, mss_bear, sweep_low, sweep_high
    )
    if trend == "BULLISH" and is_bullish_any:
        level = 3 if cisd_bull else (2 if mss_bull else 1)
        return "LONG", level
    if trend == "BEARISH" and is_bearish_any:
        level = 3 if cisd_bear else (2 if mss_bear else 1)
        return "SHORT", level
    return None, 0


def display_signal(
    cisd_bull: bool,
    cisd_bear: bool,
    mss_bull: bool,
    mss_bear: bool,
    sweep_low: bool,
    sweep_high: bool,
) -> Tuple[Optional[str], int, Optional[str]]:
    """依即時看板既定優先序回傳 (direction, level, signal_key) 供終端/Telegram 文案顯示。"""
    if cisd_bull:
        return "LONG", 3, "CISD_BULL"
    if cisd_bear:
        return "SHORT", 3, "CISD_BEAR"
    if mss_bull:
        return "LONG", 2, "MSS_BULL"
    if mss_bear:
        return "SHORT", 2, "MSS_BEAR"
    if sweep_low:
        return "LONG", 1, "SWEEP_LOW"
    if sweep_high:
        return "SHORT", 1, "SWEEP_HIGH"
    return None, 0, None


def entry_block_reason(
    cfg: EngineRuleConfig,
    bar_sec: int,
    is_closing_bar: bool,
    is_volatile: bool,
    signal_level: int,
) -> Optional[str]:
    """檢查新開倉／加碼濾網條件，通過回傳 None，否則回傳人類可讀的阻擋原因。"""
    if cfg.isq_mode and (cfg.isq_start_sec <= bar_sec <= cfg.isq_end_sec):
        return f"當沖強平時段 ({cfg.intraday_exit_start}-{cfg.intraday_exit_end})"
    if cfg.time_filter and not (cfg.entry_start_sec <= bar_sec <= cfg.entry_end_sec):
        return f"非進場時段 ({cfg.entry_window_start}-{cfg.entry_window_end})"
    if cfg.skip_session_end and is_closing_bar:
        return f"休市前最後一根 {cfg.ltf_minutes}M K 棒 (skip_session_end)"
    if not is_volatile:
        return "波動率不足 (is_volatile=False)"
    if signal_level < cfg.min_signal_level:
        return f"訊號星級 ({signal_level}★) 低於門檻 min_signal_level={cfg.min_signal_level}★"
    return None
