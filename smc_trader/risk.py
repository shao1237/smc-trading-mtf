import math
from typing import Dict, Optional, Tuple
import numpy as np


def resolve_sl_bounds(
    ref_price: float,
    sl_scale_mode: str = "pct",
    min_sl_points: float = 30.0,
    max_sl_points: float = 999.0,
    min_sl_pct: float = 0.0015,
    max_sl_pct: float = 0.0080,
) -> Tuple[float, float]:
    """依 sl_scale_mode ('pct' 或 'points') 計算當下價格對應的 (min_dist, max_dist) 點數上下限。"""
    if sl_scale_mode == "pct" and ref_price > 0:
        min_d = max(float(min_sl_points), float(ref_price) * float(min_sl_pct))
        max_d = min(float(max_sl_points), float(ref_price) * float(max_sl_pct))
        if max_d < min_d:
            max_d = min_d
        return min_d, max_d
    min_d = float(min_sl_points)
    max_d = max(min_d, float(max_sl_points))
    return min_d, max_d


def compute_sl_tp_levels(
    direction: str,
    entry_price: float,
    ref_close: float,
    ob_low: Optional[float],
    ob_high: Optional[float],
    confirmed_sl: Optional[float],
    confirmed_sh: Optional[float],
    leg_low: Optional[float],
    leg_high: Optional[float],
    sl_mode: str = "two_stage",
    tp1_rr: float = 2.0,
    default_rr: float = 3.0,
    sl_scale_mode: str = "pct",
    min_sl_points: float = 30.0,
    max_sl_points: float = 999.0,
    max_sl2_points: Optional[float] = None,
    min_sl_pct: float = 0.0015,
    max_sl_pct: float = 0.0080,
) -> Dict[str, float]:
    """統一回測與實盤的 SL1 / SL2 / TP1 / TP2 計算邏輯（Single Source of Truth）。"""
    def _valid(v: Optional[float]) -> bool:
        return v is not None and not (isinstance(v, float) and (math.isnan(v) or np.isnan(v)))

    scale_ref = float(ref_close) if _valid(ref_close) and float(ref_close) > 0 else float(entry_price)
    min_d1, max_d1 = resolve_sl_bounds(
        scale_ref,
        sl_scale_mode=sl_scale_mode,
        min_sl_points=min_sl_points,
        max_sl_points=max_sl_points,
        min_sl_pct=min_sl_pct,
        max_sl_pct=max_sl_pct,
    )
    eff_max_sl2 = max_sl2_points if max_sl2_points is not None else max_sl_points
    min_d2, max_d2 = resolve_sl_bounds(
        scale_ref,
        sl_scale_mode=sl_scale_mode,
        min_sl_points=min_sl_points,
        max_sl_points=eff_max_sl2,
        min_sl_pct=min_sl_pct,
        max_sl_pct=max_sl_pct,
    )

    ep = float(entry_price)
    if direction == "LONG":
        if _valid(ob_low):
            sl_base = float(ob_low)
        elif _valid(confirmed_sl):
            sl_base = float(confirmed_sl)
        elif _valid(leg_low):
            sl_base = float(leg_low)
        else:
            sl_base = scale_ref - min_d1

        sl2_base = float(leg_low) if _valid(leg_low) else sl_base
        dist1 = max(min_d1, min(max_d1, ep - sl_base))
        dist2 = max(min_d2, min(max_d2, ep - sl2_base))
        sl1 = ep - dist1
        sl2 = min(ep - dist2, sl1) if sl_mode == "two_stage" else sl1
        tp1 = ep + dist1 * float(tp1_rr)
        tp2 = ep + dist1 * float(default_rr)
    else:
        if _valid(ob_high):
            sl_base = float(ob_high)
        elif _valid(confirmed_sh):
            sl_base = float(confirmed_sh)
        elif _valid(leg_high):
            sl_base = float(leg_high)
        else:
            sl_base = scale_ref + min_d1

        sl2_base = float(leg_high) if _valid(leg_high) else sl_base
        dist1 = max(min_d1, min(max_d1, sl_base - ep))
        dist2 = max(min_d2, min(max_d2, sl2_base - ep))
        sl1 = ep + dist1
        sl2 = max(ep + dist2, sl1) if sl_mode == "two_stage" else sl1
        tp1 = ep - dist1 * float(tp1_rr)
        tp2 = ep - dist1 * float(default_rr)

    return {
        "sl1": sl1,
        "sl2": sl2,
        "tp1": tp1,
        "tp2": tp2,
        "dist1": dist1,
        "dist2": abs(ep - sl2),
        "min_dist": min_d1,
        "max_dist": max_d1,
    }


def calculate_futures_pnl(
    entry_price: float,
    exit_price: float,
    direction: str,
    lots: int,
    point_value: float,
    roundtrip_slippage_points: float,
    commission_per_side: float,
    tax_rate: float,
) -> Dict[str, float]:
    """統一回測與實盤之期貨平倉點數、手續費、期交稅與淨損益公式（Single Source of Truth）。"""
    direction_multiplier = 1 if direction == "LONG" else -1
    gross_points = (exit_price - entry_price) * direction_multiplier
    net_points = gross_points - roundtrip_slippage_points
    commission_cost = 2.0 * commission_per_side * lots
    tax_cost = (
        round(entry_price * point_value * lots * tax_rate)
        + round(exit_price * point_value * lots * tax_rate)
    ) if tax_rate > 0 else 0.0
    trading_cost = commission_cost + tax_cost
    net_pnl = net_points * point_value * lots - trading_cost
    return {
        "gross_points": gross_points,
        "net_points": net_points,
        "commission_cost": commission_cost,
        "tax_cost": tax_cost,
        "trading_cost": trading_cost,
        "net_pnl": net_pnl,
    }
