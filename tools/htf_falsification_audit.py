from __future__ import annotations

import argparse
import concurrent.futures
import gc
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smc_trader.backtester import Backtester
from smc_trader.config import (
    FUTURES_TAX_RATE,
    INITIAL_CAPITAL,
    resolve_commission_for_contract,
    resolve_point_value_for_contract,
)
from smc_trader.data_provider import normalize_1m_timestamps, resample_timeframe
from smc_trader.risk import calculate_futures_pnl
from smc_trader.smc_detector import SMCDetector
from smc_trader.stats_validator import StatsValidator

HALF_YEARS: List[Tuple[str, pd.Timestamp, pd.Timestamp]] = [
    ("2022_H1", pd.Timestamp("2022-01-01"), pd.Timestamp("2022-07-01")),
    ("2022_H2", pd.Timestamp("2022-07-01"), pd.Timestamp("2023-01-01")),
    ("2023_H1", pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-01")),
    ("2023_H2", pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01")),
    ("2024_H1", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-07-01")),
    ("2024_H2", pd.Timestamp("2024-07-01"), pd.Timestamp("2025-01-01")),
    ("2025_H1", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-07-01")),
    ("2025_H2", pd.Timestamp("2025-07-01"), pd.Timestamp("2026-01-01")),
    ("2026_H1", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-07-01")),
    ("2026_H2", pd.Timestamp("2026-07-01"), pd.Timestamp("2027-01-01")),
]

TF_PAIRS: List[Tuple[str, int, int]] = [
    ("60M_15M", 60, 15),
    ("120M_30M", 120, 30),
    ("240M_60M", 240, 60),
    ("1D_60M", 1440, 60),
]

SLIP_LEVELS: List[float] = [2.0, 4.0, 6.0, 8.0]
CONTRACTS: List[str] = ["MXFR1", "TMFR1"]
PATHS: List[str] = ["ohlc", "reverse_ohlc"]


@dataclass(frozen=True)
class ArchSpec:
    family: str  # "SMC" or "CTRL_DONCHIAN"
    arch_id: str
    tp_mode: str
    tp1_rr: float
    default_rr: float
    min_signal_level: int
    signal_mask: str  # "all", "sweep_only", "mss_only", "donchian"


SMC_ARCHS: List[ArchSpec] = [
    ArchSpec("SMC", "S1_single3R", "single", 2.0, 3.0, 1, "all"),
    ArchSpec("SMC", "S2_twoStage48R", "two_stage", 2.0, 4.8, 1, "all"),
    ArchSpec("SMC", "S3_sweepOnly", "two_stage", 2.0, 4.8, 1, "sweep_only"),
    ArchSpec("SMC", "S4_mssOnly", "two_stage", 2.0, 4.8, 2, "mss_only"),
]

DONCHIAN_ARCHS: List[ArchSpec] = [
    ArchSpec("CTRL_DONCHIAN", "S1_single3R", "single", 2.0, 3.0, 1, "donchian"),
    ArchSpec("CTRL_DONCHIAN", "S2_twoStage48R", "two_stage", 2.0, 4.8, 1, "donchian"),
]


_WORKER_CACHE: Dict[str, pd.DataFrame] = {}


def _load_frame_cached(frame_path: str) -> pd.DataFrame:
    df = _WORKER_CACHE.get(frame_path)
    if df is None:
        if len(_WORKER_CACHE) >= 2:
            _WORKER_CACHE.clear()
            gc.collect()
        df = pd.read_pickle(frame_path)
        _WORKER_CACHE[frame_path] = df
    return df


def _apply_signal_mask(df_exec: pd.DataFrame, signal_mask: str) -> pd.DataFrame:
    if signal_mask == "all" or signal_mask == "donchian":
        return df_exec
    masked = df_exec.copy(deep=False)
    false_arr = np.zeros(len(masked), dtype=bool)
    if signal_mask == "sweep_only":
        masked["mss_bullish"] = false_arr
        masked["mss_bearish"] = false_arr
        masked["cisd_bullish"] = false_arr
        masked["cisd_bearish"] = false_arr
    elif signal_mask == "mss_only":
        masked["sweep_low"] = false_arr
        masked["sweep_high"] = false_arr
        masked["cisd_bullish"] = false_arr
        masked["cisd_bearish"] = false_arr
    else:
        raise ValueError(f"Unknown signal_mask: {signal_mask}")
    return masked


def _run_single_backtest_task(task: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    df_exec = _load_frame_cached(task["frame_path"])
    df_in = _apply_signal_mask(df_exec, task["signal_mask"])

    if task.get("rand_seed") is not None:
        df_in = _mutate_random_entries(
            df_in,
            eligible_positions=task["eligible_positions"],
            n_triggers=task["n_triggers"],
            seed=task["rand_seed"],
        )

    bt = Backtester(
        preset="cand2",
        initial_capital=INITIAL_CAPITAL,
        point_value=task["point_value"],
        commission=task["commission"],
        slippage=2.0,
        tax_rate=FUTURES_TAX_RATE,
        htf_minutes=task["htf_min"],
        ltf_minutes=task["ltf_min"],
        entry_mode="market",
        sl_mode="two_stage",
        tp_mode=task["tp_mode"],
        tp1_rr=task["tp1_rr"],
        default_rr=task["default_rr"],
        sl_scale_mode="pct",
        min_sl_pct=0.0025,
        max_sl_pct=0.0150,
        min_sl_points=30.0,
        max_sl_points=999.0,
        time_filter=False,
        isq_mode=False,
        add_on_mode=False,
        order_lots=2,
        min_signal_level=task["min_signal_level"],
        intrabar_path=task["intrabar_path"],
    )
    trades, _ = bt.run(df_in)
    return task["run_key"], trades


def _mutate_random_entries(
    df_exec: pd.DataFrame,
    eligible_positions: np.ndarray,
    n_triggers: int,
    seed: int,
) -> pd.DataFrame:
    """Replace timing/trend on an execution frame with uniformly random LTF closes (50/50 L/S)."""
    rng = np.random.default_rng(seed)
    out = df_exec.copy(deep=False)
    n = len(out)

    k = min(int(n_triggers), len(eligible_positions))
    chosen = rng.choice(eligible_positions, size=k, replace=False) if k > 0 else np.array([], dtype=int)
    dirs = rng.integers(0, 2, size=len(chosen))  # 1 -> BULLISH/LONG, 0 -> BEARISH/SHORT

    trend_arr = np.full(n, "NONE", dtype=object)
    vol_arr = np.zeros(n, dtype=bool)
    sw_low = np.zeros(n, dtype=bool)
    sw_high = np.zeros(n, dtype=bool)
    false_arr = np.zeros(n, dtype=bool)

    if len(chosen) > 0:
        long_idx = chosen[dirs == 1]
        short_idx = chosen[dirs == 0]
        trend_arr[long_idx] = "BULLISH"
        trend_arr[short_idx] = "BEARISH"
        vol_arr[chosen] = True
        sw_low[long_idx] = True
        sw_high[short_idx] = True

    out["trend_5m"] = trend_arr
    out["is_volatile"] = vol_arr
    out["sweep_low"] = sw_low
    out["sweep_high"] = sw_high
    out["mss_bullish"] = false_arr
    out["mss_bearish"] = false_arr
    out["cisd_bullish"] = false_arr
    out["cisd_bearish"] = false_arr
    return out


def build_smc_exec_frame(df_1m: pd.DataFrame, htf_min: int, ltf_min: int) -> Tuple[pd.DataFrame, np.ndarray]:
    df_htf = resample_timeframe(df_1m, htf_min, include_last_1m_ts=True, session_anchored=True)
    df_ltf = resample_timeframe(df_1m, ltf_min, include_last_1m_ts=True, session_anchored=True)
    det = SMCDetector(
        htf_minutes=htf_min,
        ltf_minutes=ltf_min,
        htf_buffer_scale_mode="pct",
        htf_buffer_min_pct=0.0004,
        htf_buffer_max_pct=0.0050,
        pullback_buffer_atr_mult=1.0,
        cisd_time_filter=False,
        continuous_session_indicators=True,
    )
    hp = det.process_htf_structure(df_htf, htf_minutes=htf_min)
    lp = det.process_ltf_signals(df_ltf, hp, htf_minutes=htf_min, ltf_minutes=ltf_min)
    exec_df = det.build_1m_execution_frame(df_1m, lp, ltf_minutes=ltf_min, skip_session_end=True)

    # Identify all non-session-end LTF bar close indices on exec_df for CTRL_RAND sampling
    ltf_close_ts = set(pd.to_datetime(df_ltf["last_1m_ts"]).tolist())
    ts_s = pd.to_datetime(exec_df["ts"])
    next_gap = ts_s.shift(-1) - ts_s
    gap_block = next_gap.gt(pd.Timedelta(minutes=15)).fillna(True)
    hm = ts_s.dt.hour * 60 + ts_s.dt.minute
    win = max(1, int(ltf_min))
    cal_block = ((13 * 60 + 45 - win <= hm) & (hm < 13 * 60 + 45)) | (
        (5 * 60 - win <= hm) & (hm < 5 * 60)
    )
    eligible_mask = ts_s.isin(ltf_close_ts) & (~(gap_block | cal_block))
    eligible_idx = np.flatnonzero(eligible_mask.to_numpy())
    return exec_df, eligible_idx


def build_donchian_exec_frame(df_1m: pd.DataFrame, htf_min: int, ltf_min: int) -> pd.DataFrame:
    df_htf = resample_timeframe(df_1m, htf_min, include_last_1m_ts=True, session_anchored=True)
    df_ltf = resample_timeframe(df_1m, ltf_min, include_last_1m_ts=True, session_anchored=True)

    df_htf["ema20"] = df_htf["close"].ewm(span=20, adjust=False, min_periods=20).mean()
    df_htf["trend_5m"] = np.where(
        df_htf["ema20"].isna(),
        "NONE",
        np.where(df_htf["close"] > df_htf["ema20"], "BULLISH", "BEARISH"),
    )
    df_htf["available_ts"] = pd.to_datetime(df_htf["bar_close_ts"])

    df_ltf["decision_ts"] = pd.to_datetime(df_ltf["bar_close_ts"])
    df_ltf = df_ltf.sort_values("decision_ts").reset_index(drop=True)
    htf_ref = df_htf[["available_ts", "trend_5m"]].sort_values("available_ts")

    merged = pd.merge_asof(
        df_ltf,
        htf_ref,
        left_on="decision_ts",
        right_on="available_ts",
        direction="backward",
    )
    merged["trend_5m"] = merged["trend_5m"].fillna("NONE")

    dc_upper = merged["high"].shift(1).rolling(window=20, min_periods=20).max()
    dc_lower = merged["low"].shift(1).rolling(window=20, min_periods=20).min()
    valid_dc = dc_upper.notna() & dc_lower.notna()

    merged["is_volatile"] = True
    merged["sweep_low"] = False
    merged["sweep_high"] = False
    merged["mss_bullish"] = ((merged["close"] > dc_upper) & valid_dc).astype(bool)
    merged["mss_bearish"] = ((merged["close"] < dc_lower) & valid_dc).astype(bool)
    merged["cisd_bullish"] = False
    merged["cisd_bearish"] = False

    merged["bullish_ob_low"] = dc_lower
    merged["bullish_ob_high"] = merged["close"]
    merged["leg_low_1m"] = dc_lower
    merged["confirmed_sl_1m"] = dc_lower

    merged["bearish_ob_high"] = dc_upper
    merged["bearish_ob_low"] = merged["close"]
    merged["leg_high_1m"] = dc_upper
    merged["confirmed_sh_1m"] = dc_upper
    merged["ref_close_ltf"] = merged["close"]

    return SMCDetector.build_1m_execution_frame(
        df_1m, merged, ltf_minutes=ltf_min, skip_session_end=True
    )


def _compute_stressed_pnl_by_slip(
    trades: List[Dict[str, Any]], slip_levels: List[float]
) -> Dict[float, List[float]]:
    out: Dict[float, List[float]] = {s: [] for s in slip_levels}
    for t in trades:
        for s in slip_levels:
            res = calculate_futures_pnl(
                entry_price=float(t["entry_price"]),
                exit_price=float(t["exit_price"]),
                direction=str(t["direction"]),
                lots=int(t["qty"]),
                point_value=float(t["point_value"]),
                roundtrip_slippage_points=2.0 * s,
                commission_per_side=float(t["commission_per_side"]),
                tax_rate=FUTURES_TAX_RATE,
            )
            if abs(s - 2.0) < 1e-9 and abs(res["net_pnl"] - float(t["pnl"])) > 1e-3:
                raise AssertionError(
                    f"Slip=2 recomputation mismatch: {res['net_pnl']} vs {t['pnl']}"
                )
            out[s].append(float(res["net_pnl"]))
    return out


def _compute_max_drawdown(pnls: List[float], initial_capital: float = INITIAL_CAPITAL) -> float:
    if not pnls:
        return 0.0
    eq = initial_capital + np.cumsum(np.asarray(pnls, dtype=float))
    curve = np.insert(eq, 0, initial_capital)
    peaks = np.maximum.accumulate(curve)
    dds = peaks - curve
    return float(np.max(dds))


def evaluate_run_metrics(
    trades: List[Dict[str, Any]],
    mcpt_permutations: int = 2000,
    bootstrap_iters: int = 2000,
) -> Dict[str, Any]:
    if not trades:
        return {
            "n_positions": 0,
            "n_legs": 0,
            "total_lots": 0,
            "mean_gross_pts_per_lot": 0.0,
            "net_slip2": 0.0,
            "net_slip4": 0.0,
            "net_slip6": 0.0,
            "net_slip8": 0.0,
            "win_rate_pos": 0.0,
            "profit_factor_slip2": 0.0,
            "profit_factor_slip4": 0.0,
            "mdd_slip2": 0.0,
            "mdd_slip4": 0.0,
            "mdd_slip6": 0.0,
            "mdd_slip8": 0.0,
            "net_over_mdd_slip2": 0.0,
            "net_over_mdd_slip4": 0.0,
            "net_over_mdd_slip6": 0.0,
            "net_over_mdd_slip8": 0.0,
            "net_ex_top5": 0.0,
            "net_2022_2024": 0.0,
            "pos_half_years": 0,
            "t_stat_net": 0.0,
            "p_net": 1.0,
            "p_two_sided": 1.0,
            "p_gross": 1.0,
            "p_bonf": 1.0,
            "blk10_low": 0.0,
            "blk10_high": 0.0,
            "half_years": [],
        }

    stressed_by_leg = _compute_stressed_pnl_by_slip(trades, SLIP_LEVELS)

    # Map leg index via id(t)
    id_to_idx = {id(t): i for i, t in enumerate(trades)}
    groups = StatsValidator._group_trades_by_position(trades)

    pos_records = []
    total_lots = 0
    total_gross_pts_x_lots = 0.0
    for grp in groups:
        idxs = [id_to_idx[id(x)] for x in grp]
        entry_ts = pd.Timestamp(grp[0]["entry_time"])
        exit_ts = max(pd.Timestamp(x["exit_time"]) for x in grp)
        lots_pos = sum(int(x["qty"]) for x in grp)
        total_lots += lots_pos
        total_gross_pts_x_lots += sum(float(x["gross_points"]) * int(x["qty"]) for x in grp)
        pnl_s2 = sum(stressed_by_leg[2.0][k] for k in idxs)
        pnl_s4 = sum(stressed_by_leg[4.0][k] for k in idxs)
        pnl_s6 = sum(stressed_by_leg[6.0][k] for k in idxs)
        pnl_s8 = sum(stressed_by_leg[8.0][k] for k in idxs)
        pos_records.append(
            {
                "entry_time": entry_ts,
                "exit_time": exit_ts,
                "lots": lots_pos,
                "gross_pts_weighted": sum(float(x["gross_points"]) * int(x["qty"]) for x in grp),
                "pnl_s2": pnl_s2,
                "pnl_s4": pnl_s4,
                "pnl_s6": pnl_s6,
                "pnl_s8": pnl_s8,
            }
        )

    pos_df = pd.DataFrame(pos_records).sort_values("entry_time").reset_index(drop=True)
    n_positions = len(pos_df)
    net_slip2 = float(pos_df["pnl_s2"].sum())
    net_slip4 = float(pos_df["pnl_s4"].sum())
    net_slip6 = float(pos_df["pnl_s6"].sum())
    net_slip8 = float(pos_df["pnl_s8"].sum())
    mean_gross_pts = float(total_gross_pts_x_lots / total_lots) if total_lots > 0 else 0.0

    win_rate_pos = float((pos_df["pnl_s2"] > 0).mean() * 100.0) if n_positions > 0 else 0.0

    def _pf(vals: pd.Series) -> float:
        wins = float(vals[vals > 0].sum())
        losses = float(-vals[vals < 0].sum())
        if losses <= 0.0:
            return 999.0 if wins > 0 else 0.0
        return wins / losses

    mdd_slip2 = _compute_max_drawdown(stressed_by_leg[2.0])
    mdd_slip4 = _compute_max_drawdown(stressed_by_leg[4.0])
    mdd_slip6 = _compute_max_drawdown(stressed_by_leg[6.0])
    mdd_slip8 = _compute_max_drawdown(stressed_by_leg[8.0])

    top5_sum = float(pos_df["pnl_s2"].nlargest(min(5, n_positions)).sum())
    net_ex_top5 = net_slip2 - top5_sum

    regime_22_24 = pos_df[pos_df["entry_time"] < pd.Timestamp("2025-01-01")]
    net_2022_2024 = float(regime_22_24["pnl_s2"].sum())

    hy_rows = []
    pos_half_years = 0
    for label, start_ts, end_ts in HALF_YEARS:
        sub = pos_df[(pos_df["entry_time"] >= start_ts) & (pos_df["entry_time"] < end_ts)]
        hy_net2 = float(sub["pnl_s2"].sum())
        hy_net4 = float(sub["pnl_s4"].sum())
        hy_lots = int(sub["lots"].sum())
        hy_gross_pts = float(sub["gross_pts_weighted"].sum() / hy_lots) if hy_lots > 0 else 0.0
        if hy_net2 > 0.0:
            pos_half_years += 1
        hy_rows.append(
            {
                "half_year": label,
                "n_positions": int(len(sub)),
                "lots": hy_lots,
                "mean_gross_pts_per_lot": hy_gross_pts,
                "net_slip2": hy_net2,
                "net_slip4": hy_net4,
            }
        )

    sv = StatsValidator()
    mcpt = sv.run_mcpt(trades, num_permutations=mcpt_permutations)
    blk = sv.run_block_bootstrap_ci(trades, block_size=10, num_bootstrap=bootstrap_iters)
    p_net = float(mcpt["p_value"])

    return {
        "n_positions": n_positions,
        "n_legs": len(trades),
        "total_lots": total_lots,
        "mean_gross_pts_per_lot": mean_gross_pts,
        "net_slip2": net_slip2,
        "net_slip4": net_slip4,
        "net_slip6": net_slip6,
        "net_slip8": net_slip8,
        "win_rate_pos": win_rate_pos,
        "profit_factor_slip2": _pf(pos_df["pnl_s2"]),
        "profit_factor_slip4": _pf(pos_df["pnl_s4"]),
        "mdd_slip2": mdd_slip2,
        "mdd_slip4": mdd_slip4,
        "mdd_slip6": mdd_slip6,
        "mdd_slip8": mdd_slip8,
        "net_over_mdd_slip2": (net_slip2 / mdd_slip2) if mdd_slip2 > 0 else 0.0,
        "net_over_mdd_slip4": (net_slip4 / mdd_slip4) if mdd_slip4 > 0 else 0.0,
        "net_over_mdd_slip6": (net_slip6 / mdd_slip6) if mdd_slip6 > 0 else 0.0,
        "net_over_mdd_slip8": (net_slip8 / mdd_slip8) if mdd_slip8 > 0 else 0.0,
        "net_ex_top5": net_ex_top5,
        "net_2022_2024": net_2022_2024,
        "pos_half_years": pos_half_years,
        "t_stat_net": float(mcpt["t_stat_net"]),
        "p_net": p_net,
        "p_two_sided": float(mcpt["p_value_two_sided"]),
        "p_gross": float(mcpt["p_value_gross"]),
        "p_bonf": min(1.0, p_net * 16.0),
        "blk10_low": float(blk["low_ci"]),
        "blk10_high": float(blk["high_ci"]),
        "half_years": hy_rows,
    }


def compute_buy_and_hold(df_1m: pd.DataFrame) -> List[Dict[str, Any]]:
    entry_price = float(df_1m.iloc[1]["open"])
    exit_price = float(df_1m.iloc[-1]["close"])
    closes = df_1m["close"].to_numpy(dtype=float)
    peaks = np.maximum.accumulate(closes)
    max_dd_pts = float(np.max(peaks - closes))
    rows = []
    for contract in CONTRACTS:
        pv = resolve_point_value_for_contract(contract)
        comm = resolve_commission_for_contract(contract)
        res = calculate_futures_pnl(
            entry_price=entry_price,
            exit_price=exit_price,
            direction="LONG",
            lots=2,
            point_value=pv,
            roundtrip_slippage_points=4.0,
            commission_per_side=comm,
            tax_rate=FUTURES_TAX_RATE,
        )
        mdd_ntd = max_dd_pts * pv * 2.0
        rows.append(
            {
                "contract": contract,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "gross_points": float(res["gross_points"]),
                "net_pnl_2lots": float(res["net_pnl"]),
                "mdd_pts": max_dd_pts,
                "mdd_ntd_2lots": mdd_ntd,
                "net_over_mdd": float(res["net_pnl"] / mdd_ntd) if mdd_ntd > 0 else 0.0,
            }
        )
    return rows


def count_aligned_signal_bars(df_exec: pd.DataFrame, min_signal_level: int) -> int:
    trend = df_exec["trend_5m"].to_numpy()
    vol = df_exec["is_volatile"].to_numpy(dtype=bool)
    c_b = df_exec["cisd_bullish"].to_numpy(dtype=bool)
    c_s = df_exec["cisd_bearish"].to_numpy(dtype=bool)
    m_b = df_exec["mss_bullish"].to_numpy(dtype=bool)
    m_s = df_exec["mss_bearish"].to_numpy(dtype=bool)
    s_l = df_exec["sweep_low"].to_numpy(dtype=bool)
    s_h = df_exec["sweep_high"].to_numpy(dtype=bool)

    bull_lvl = np.where(c_b, 3, np.where(m_b, 2, np.where(s_l, 1, 0)))
    bear_lvl = np.where(c_s, 3, np.where(m_s, 2, np.where(s_h, 1, 0)))
    sig_ok = ((trend == "BULLISH") & (bull_lvl >= min_signal_level)) | (
        (trend == "BEARISH") & (bear_lvl >= min_signal_level)
    )
    return int(np.sum(vol & sig_ok))


def _evaluate_gates(ohlc: Dict[str, Any], rev: Dict[str, Any]) -> Dict[str, bool]:
    g1 = (120 <= ohlc["n_positions"] <= 700) and (ohlc["mean_gross_pts_per_lot"] >= 15.0)
    g2 = (
        ohlc["net_slip4"] > 0.0
        and rev["net_slip4"] > 0.0
        and ohlc["net_slip6"] > 0.0
    )
    g3 = (
        ohlc["t_stat_net"] >= 2.0
        and ohlc["p_net"] < 0.05
        and ohlc["blk10_low"] > 0.0
    )
    g4 = (
        ohlc["net_ex_top5"] > 0.0
        and ohlc["net_2022_2024"] > 0.0
        and ohlc["pos_half_years"] >= 6
    )
    return {
        "gate1_freq_gross": g1,
        "gate2_dualpath_slip": g2,
        "gate3_stats": g3,
        "gate4_robustness": g4,
        "gates1_to_4_pass": g1 and g2 and g3 and g4,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="5-Year High-Timeframe SMC Falsification Audit")
    parser.add_argument(
        "--csv",
        default=str(ROOT / "data_cache" / "shioaji_TXFR1_complete.csv"),
        help="Path to 5-year 1M TXFR1 CSV",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "reports"),
        help="Directory for CSV and Markdown audit outputs",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 4),
        help="Parallel worker count for Backtester runs",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading and normalizing 5Y dataset: {csv_path}", flush=True)
    df_raw = pd.read_csv(csv_path)
    df_1m = normalize_1m_timestamps(df_raw)
    del df_raw
    gc.collect()
    print(
        f"      Loaded {len(df_1m):,} 1M bars | {df_1m['ts'].iloc[0]} -> {df_1m['ts'].iloc[-1]}",
        flush=True,
    )

    bh_rows = compute_buy_and_hold(df_1m)

    with tempfile.TemporaryDirectory(prefix="htf_audit_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        frame_registry: Dict[Tuple[str, str], str] = {}
        eligible_registry: Dict[str, np.ndarray] = {}
        signal_count_registry: Dict[Tuple[str, str], int] = {}

        print("[2/6] Precomputing session-anchored execution frames for 4 TF pairs...", flush=True)
        for tf_label, htf_min, ltf_min in TF_PAIRS:
            t_tf = time.perf_counter()
            smc_exec, elig_idx = build_smc_exec_frame(df_1m, htf_min, ltf_min)
            smc_path = str(tmp_dir / f"smc_{tf_label}.pkl")
            smc_exec.to_pickle(smc_path)
            frame_registry[("SMC", tf_label)] = smc_path
            eligible_registry[tf_label] = elig_idx

            for arch in SMC_ARCHS:
                masked_tmp = _apply_signal_mask(smc_exec, arch.signal_mask)
                signal_count_registry[(tf_label, arch.arch_id)] = count_aligned_signal_bars(
                    masked_tmp, arch.min_signal_level
                )

            dc_exec = build_donchian_exec_frame(df_1m, htf_min, ltf_min)
            dc_path = str(tmp_dir / f"donchian_{tf_label}.pkl")
            dc_exec.to_pickle(dc_path)
            frame_registry[("CTRL_DONCHIAN", tf_label)] = dc_path

            print(
                f"      {tf_label} ({htf_min}M/{ltf_min}M) ready in {time.perf_counter() - t_tf:.2f}s | eligible LTF closes={len(elig_idx):,}",
                flush=True,
            )
            del smc_exec, dc_exec
            gc.collect()

        # Build all 96 main Backtester tasks (16 SMC + 8 Donchian) x 2 contracts x 2 paths
        main_tasks: List[Dict[str, Any]] = []
        meta_by_key: Dict[str, Dict[str, Any]] = {}
        for tf_label, htf_min, ltf_min in TF_PAIRS:
            for arch in SMC_ARCHS + DONCHIAN_ARCHS:
                config_id = f"{arch.family}_{tf_label}_{arch.arch_id}"
                for contract in CONTRACTS:
                    pv = resolve_point_value_for_contract(contract)
                    comm = resolve_commission_for_contract(contract)
                    for path in PATHS:
                        run_key = f"{config_id}__{contract}__{path}"
                        main_tasks.append(
                            {
                                "run_key": run_key,
                                "frame_path": frame_registry[(arch.family, tf_label)],
                                "signal_mask": arch.signal_mask,
                                "htf_min": htf_min,
                                "ltf_min": ltf_min,
                                "tp_mode": arch.tp_mode,
                                "tp1_rr": arch.tp1_rr,
                                "default_rr": arch.default_rr,
                                "min_signal_level": arch.min_signal_level,
                                "point_value": pv,
                                "commission": comm,
                                "intrabar_path": path,
                            }
                        )
                        meta_by_key[run_key] = {
                            "config_id": config_id,
                            "family": arch.family,
                            "tf_pair": tf_label,
                            "htf_min": htf_min,
                            "ltf_min": ltf_min,
                            "arch_id": arch.arch_id,
                            "tp_mode": arch.tp_mode,
                            "tp1_rr": arch.tp1_rr,
                            "default_rr": arch.default_rr,
                            "min_signal_level": arch.min_signal_level,
                            "contract": contract,
                            "intrabar_path": path,
                        }

        print(
            f"[3/6] Running {len(main_tasks)} full 5Y Backtester matrix runs (workers={args.workers})...",
            flush=True,
        )
        t_bt = time.perf_counter()
        raw_results: Dict[str, List[Dict[str, Any]]] = {}
        if args.workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                for idx_done, (rk, tr) in enumerate(
                    pool.map(_run_single_backtest_task, main_tasks), start=1
                ):
                    raw_results[rk] = tr
                    if idx_done % 24 == 0 or idx_done == len(main_tasks):
                        print(
                            f"      Backtests completed: {idx_done}/{len(main_tasks)} ({time.perf_counter() - t_bt:.1f}s)",
                            flush=True,
                        )
        else:
            for idx_done, tsk in enumerate(main_tasks, start=1):
                rk, tr = _run_single_backtest_task(tsk)
                raw_results[rk] = tr
                if idx_done % 24 == 0 or idx_done == len(main_tasks):
                    print(f"      Backtests completed: {idx_done}/{len(main_tasks)}", flush=True)

        print("[4/6] Evaluating parent-position stats, MCPT, Block-10 bootstrap & stress...", flush=True)
        eval_by_key: Dict[str, Dict[str, Any]] = {}
        for rk, tr in raw_results.items():
            eval_by_key[rk] = evaluate_run_metrics(tr, mcpt_permutations=2000, bootstrap_iters=2000)

        # Pair ohlc + reverse_ohlc per (config_id, contract) to check Gates 1-4 and pick CTRL_RAND targets
        paired_summary: List[Dict[str, Any]] = []
        for tf_label, htf_min, ltf_min in TF_PAIRS:
            for arch in SMC_ARCHS + DONCHIAN_ARCHS:
                config_id = f"{arch.family}_{tf_label}_{arch.arch_id}"
                for contract in CONTRACTS:
                    k_ohlc = f"{config_id}__{contract}__ohlc"
                    k_rev = f"{config_id}__{contract}__reverse_ohlc"
                    m_ohlc = eval_by_key[k_ohlc]
                    m_rev = eval_by_key[k_rev]
                    gates = _evaluate_gates(m_ohlc, m_rev)
                    paired_summary.append(
                        {
                            "config_id": config_id,
                            "family": arch.family,
                            "tf_pair": tf_label,
                            "htf_min": htf_min,
                            "ltf_min": ltf_min,
                            "arch_id": arch.arch_id,
                            "contract": contract,
                            "signal_bars": (
                                signal_count_registry.get((tf_label, arch.arch_id), 0)
                                if arch.family == "SMC"
                                else -1
                            ),
                            "n_positions": m_ohlc["n_positions"],
                            "n_legs": m_ohlc["n_legs"],
                            "total_lots": m_ohlc["total_lots"],
                            "mean_gross_pts_per_lot": m_ohlc["mean_gross_pts_per_lot"],
                            "win_rate_pos": m_ohlc["win_rate_pos"],
                            "pf_slip2_ohlc": m_ohlc["profit_factor_slip2"],
                            "pf_slip4_ohlc": m_ohlc["profit_factor_slip4"],
                            "net_slip2_ohlc": m_ohlc["net_slip2"],
                            "net_slip4_ohlc": m_ohlc["net_slip4"],
                            "net_slip6_ohlc": m_ohlc["net_slip6"],
                            "net_slip8_ohlc": m_ohlc["net_slip8"],
                            "net_slip2_rev": m_rev["net_slip2"],
                            "net_slip4_rev": m_rev["net_slip4"],
                            "net_slip6_rev": m_rev["net_slip6"],
                            "net_slip8_rev": m_rev["net_slip8"],
                            "mdd_slip2_ohlc": m_ohlc["mdd_slip2"],
                            "mdd_slip4_ohlc": m_ohlc["mdd_slip4"],
                            "net_over_mdd_slip2": m_ohlc["net_over_mdd_slip2"],
                            "net_over_mdd_slip4": m_ohlc["net_over_mdd_slip4"],
                            "net_ex_top5": m_ohlc["net_ex_top5"],
                            "net_2022_2024": m_ohlc["net_2022_2024"],
                            "pos_half_years": m_ohlc["pos_half_years"],
                            "t_stat_net": m_ohlc["t_stat_net"],
                            "p_net": m_ohlc["p_net"],
                            "p_two_sided": m_ohlc["p_two_sided"],
                            "p_gross": m_ohlc["p_gross"],
                            "p_bonf": m_ohlc["p_bonf"],
                            "blk10_low": m_ohlc["blk10_low"],
                            "blk10_high": m_ohlc["blk10_high"],
                            "rev_n_positions": m_rev["n_positions"],
                            "rev_t_stat_net": m_rev["t_stat_net"],
                            "rev_p_net": m_rev["p_net"],
                            "rev_blk10_low": m_rev["blk10_low"],
                            "rev_net_2022_2024": m_rev["net_2022_2024"],
                            "rev_pos_half_years": m_rev["pos_half_years"],
                            "p_vs_rand_net": np.nan,
                            "p_vs_rand_t": np.nan,
                            "rand_mean_net": np.nan,
                            "rand_mean_t": np.nan,
                            "rand_mean_npos": np.nan,
                            "gate5_beats_rand": False,
                            "overall_go": False,
                            **gates,
                        }
                    )

        summary_df = pd.DataFrame(paired_summary)

        # Select CTRL_RAND targets: top 2 SMC configs on MXFR1 by t_stat_net + any SMC Gates 1-4 passers (MXFR1 or TMFR1)
        smc_all = summary_df[summary_df["family"] == "SMC"].copy()
        smc_mxf = smc_all[smc_all["contract"] == "MXFR1"].copy()
        top2_cids = smc_mxf.sort_values("t_stat_net", ascending=False).head(2)["config_id"].tolist()
        g14_cids = smc_all[smc_all["gates1_to_4_pass"]]["config_id"].tolist()
        rand_target_cids: List[str] = []
        for cid in top2_cids + g14_cids:
            if cid not in rand_target_cids:
                rand_target_cids.append(cid)

        print(
            f"[5/6] Running 100-trial CTRL_RAND per target SMC config ({len(rand_target_cids)} targets): {rand_target_cids}",
            flush=True,
        )
        rand_tasks: List[Dict[str, Any]] = []
        rand_meta: Dict[str, Dict[str, Any]] = {}
        pv_mxf = resolve_point_value_for_contract("MXFR1")
        comm_mxf = resolve_commission_for_contract("MXFR1")
        pv_tmf = resolve_point_value_for_contract("TMFR1")
        comm_tmf = resolve_commission_for_contract("TMFR1")

        for cid in rand_target_cids:
            row_mxf = smc_mxf[smc_mxf["config_id"] == cid].iloc[0]
            tf_label = str(row_mxf["tf_pair"])
            htf_min = int(row_mxf["htf_min"])
            ltf_min = int(row_mxf["ltf_min"])
            arch_id = str(row_mxf["arch_id"])
            arch = next(a for a in SMC_ARCHS if a.arch_id == arch_id)
            n_triggers = max(int(row_mxf["signal_bars"]), int(row_mxf["n_positions"]))
            elig = eligible_registry[tf_label]

            for trial in range(100):
                rk = f"RAND__{cid}__{trial:03d}"
                rand_tasks.append(
                    {
                        "run_key": rk,
                        "frame_path": frame_registry[("SMC", tf_label)],
                        "signal_mask": "all",
                        "htf_min": htf_min,
                        "ltf_min": ltf_min,
                        "tp_mode": arch.tp_mode,
                        "tp1_rr": arch.tp1_rr,
                        "default_rr": arch.default_rr,
                        "min_signal_level": 1,
                        "point_value": pv_mxf,
                        "commission": comm_mxf,
                        "intrabar_path": "ohlc",
                        "eligible_positions": elig,
                        "n_triggers": n_triggers,
                        "rand_seed": 2026000 + trial,
                    }
                )
                rand_meta[rk] = {"config_id": cid, "trial": trial}

        def _summarize_rand_trial(tr: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
            if not tr:
                empty = {"n_positions": 0.0, "net_slip2": 0.0, "t_stat_net": 0.0}
                return {"MXFR1": empty, "TMFR1": empty}
            id_to_idx = {id(x): i for i, x in enumerate(tr)}
            tmf_leg_pnls = [
                float(
                    calculate_futures_pnl(
                        entry_price=float(x["entry_price"]),
                        exit_price=float(x["exit_price"]),
                        direction=str(x["direction"]),
                        lots=int(x["qty"]),
                        point_value=pv_tmf,
                        roundtrip_slippage_points=4.0,
                        commission_per_side=comm_tmf,
                        tax_rate=FUTURES_TAX_RATE,
                    )["net_pnl"]
                )
                for x in tr
            ]
            groups = StatsValidator._group_trades_by_position(tr)
            mxf_pos = np.array([sum(float(x["pnl"]) for x in g) for g in groups], dtype=float)
            tmf_pos = np.array(
                [sum(tmf_leg_pnls[id_to_idx[id(x)]] for x in g) for g in groups], dtype=float
            )

            def _t_stat(arr: np.ndarray) -> float:
                n_p = len(arr)
                if n_p < 2:
                    return 0.0
                sd = float(np.std(arr, ddof=1))
                return float(np.mean(arr) / (sd / np.sqrt(n_p))) if sd > 1e-12 else 0.0

            n_pos = float(len(groups))
            return {
                "MXFR1": {
                    "n_positions": n_pos,
                    "net_slip2": float(np.sum(mxf_pos)),
                    "t_stat_net": _t_stat(mxf_pos),
                },
                "TMFR1": {
                    "n_positions": n_pos,
                    "net_slip2": float(np.sum(tmf_pos)),
                    "t_stat_net": _t_stat(tmf_pos),
                },
            }

        rand_results_by_key: Dict[Tuple[str, str], List[Dict[str, float]]] = {
            (cid, contract): [] for cid in rand_target_cids for contract in CONTRACTS
        }
        t_rand = time.perf_counter()
        if rand_tasks:
            if args.workers > 1:
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for idx_done, (rk, tr) in enumerate(
                        pool.map(_run_single_backtest_task, rand_tasks), start=1
                    ):
                        cid = rand_meta[rk]["config_id"]
                        res_both = _summarize_rand_trial(tr)
                        for contract in CONTRACTS:
                            rand_results_by_key[(cid, contract)].append(res_both[contract])
                        if idx_done % 50 == 0 or idx_done == len(rand_tasks):
                            print(
                                f"      CTRL_RAND completed: {idx_done}/{len(rand_tasks)} ({time.perf_counter() - t_rand:.1f}s)",
                                flush=True,
                            )
            else:
                for idx_done, tsk in enumerate(rand_tasks, start=1):
                    rk, tr = _run_single_backtest_task(tsk)
                    cid = rand_meta[rk]["config_id"]
                    res_both = _summarize_rand_trial(tr)
                    for contract in CONTRACTS:
                        rand_results_by_key[(cid, contract)].append(res_both[contract])

        # Populate CTRL_RAND results & final Gate 5 / Go-No-Go per (config_id, contract)
        rand_stats: Dict[Tuple[str, str], Dict[str, float]] = {}
        for (cid, contract), trials in rand_results_by_key.items():
            obs_row = smc_all[
                (smc_all["config_id"] == cid) & (smc_all["contract"] == contract)
            ].iloc[0]
            nets = np.array([x["net_slip2"] for x in trials], dtype=float)
            ts = np.array([x["t_stat_net"] for x in trials], dtype=float)
            npos = np.array([x["n_positions"] for x in trials], dtype=float)
            p_rand_net = float((np.sum(nets >= float(obs_row["net_slip2_ohlc"])) + 1.0) / (len(trials) + 1.0))
            p_rand_t = float((np.sum(ts >= float(obs_row["t_stat_net"])) + 1.0) / (len(trials) + 1.0))
            rand_stats[(cid, contract)] = {
                "p_vs_rand_net": p_rand_net,
                "p_vs_rand_t": p_rand_t,
                "rand_mean_net": float(np.mean(nets)),
                "rand_mean_t": float(np.mean(ts)),
                "rand_mean_npos": float(np.mean(npos)),
            }

        for idx_row in summary_df.index:
            cid = summary_df.at[idx_row, "config_id"]
            contract = summary_df.at[idx_row, "contract"]
            if (cid, contract) in rand_stats:
                st = rand_stats[(cid, contract)]
                summary_df.at[idx_row, "p_vs_rand_net"] = st["p_vs_rand_net"]
                summary_df.at[idx_row, "p_vs_rand_t"] = st["p_vs_rand_t"]
                summary_df.at[idx_row, "rand_mean_net"] = st["rand_mean_net"]
                summary_df.at[idx_row, "rand_mean_t"] = st["rand_mean_t"]
                summary_df.at[idx_row, "rand_mean_npos"] = st["rand_mean_npos"]
                g5 = (st["p_vs_rand_net"] < 0.05) and (st["p_vs_rand_t"] < 0.05)
                summary_df.at[idx_row, "gate5_beats_rand"] = g5
                summary_df.at[idx_row, "overall_go"] = bool(
                    summary_df.at[idx_row, "gates1_to_4_pass"] and g5
                )

    print("[6/6] Writing summary, stress, half-year CSVs and Markdown report...", flush=True)
    summary_csv = out_dir / "htf_audit_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    # Build halfyear & stress CSVs
    hy_all: List[Dict[str, Any]] = []
    stress_all: List[Dict[str, Any]] = []
    for rk, ev in eval_by_key.items():
        meta = meta_by_key[rk]
        for hy in ev["half_years"]:
            hy_all.append({**meta, **hy})
        for slip in SLIP_LEVELS:
            tag = {2.0: "2", 4.0: "4", 6.0: "6", 8.0: "8"}[slip]
            stress_all.append(
                {
                    **meta,
                    "slippage_per_side": slip,
                    "roundtrip_slip_pts": 2.0 * slip,
                    "n_positions": ev["n_positions"],
                    "net_pnl": ev[f"net_slip{tag}"],
                    "mdd": ev[f"mdd_slip{tag}"],
                    "net_over_mdd": ev[f"net_over_mdd_slip{tag}"],
                }
            )

    hy_csv = out_dir / "htf_audit_halfyear.csv"
    stress_csv = out_dir / "htf_audit_stress.csv"
    pd.DataFrame(hy_all).to_csv(hy_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(stress_all).to_csv(stress_csv, index=False, encoding="utf-8-sig")

    # Write detailed Markdown report (Traditional Chinese)
    elapsed = time.perf_counter() - t_start
    report_path = out_dir / "htf_audit_report.md"
    _write_markdown_report(
        report_path=report_path,
        df_1m=df_1m,
        summary_df=summary_df,
        hy_df=pd.DataFrame(hy_all),
        bh_rows=bh_rows,
        rand_target_cids=rand_target_cids,
        rand_stats=rand_stats,
        elapsed_sec=elapsed,
    )
    print(f"Done in {elapsed:.1f}s -> {report_path}", flush=True)
    return 0


def _write_markdown_report(
    report_path: Path,
    df_1m: pd.DataFrame,
    summary_df: pd.DataFrame,
    hy_df: pd.DataFrame,
    bh_rows: List[Dict[str, Any]],
    rand_target_cids: List[str],
    rand_stats: Dict[Tuple[str, str], Dict[str, float]],
    elapsed_sec: float,
) -> None:
    n_pass_14 = int(
        summary_df[(summary_df["family"] == "SMC") & (summary_df["gates1_to_4_pass"])].shape[0]
    )
    n_pass_all = int(
        summary_df[(summary_df["family"] == "SMC") & (summary_df["overall_go"])].shape[0]
    )
    verdict = "GO（通過預先註冊全數檢定）" if n_pass_all > 0 else "NO-GO（未達高時框進場端量化存活標準）"

    lines: List[str] = []
    lines.append("# 5 年高時框進場端 SMC 預先註冊證偽稽核報告（`shioaji_TXFR1_complete.csv`）")
    lines.append("")
    lines.append(f"- **樣本範圍**：`{df_1m['ts'].iloc[0]}` ～ `{df_1m['ts'].iloc[-1]}`（共 `{len(df_1m):,}` 根 1M K 棒）")
    lines.append("- **預先註冊組合**：4 組時框對（`60M/15M`、`120M/30M`、`240M/60M`、`1D/60M`）× 4 種架構（`S1_single3R`、`S2_twoStage48R`、`S3_sweepOnly`、`S4_mssOnly`）= **16 組 SMC 配置**，另設 `CTRL_DONCHIAN`（8 組）、`CTRL_RAND`（每目標 100 次隨機進場）、`CTRL_BH`（買進持有 2 口）。")
    lines.append("- **風險參數鎖定**：`sl_scale_mode='pct'`，`0.25% ~ 1.50%`（`min_sl_points=30, max_sl_points=999`），`order_lots=2`，基準滑價 `2.0 pt/side`（來回 `4 pt`），壓力測試 `4 / 6 / 8 pt/side`（來回 `8 / 12 / 16 pt`），雙路徑 `ohlc` 與 `reverse_ohlc`。")
    lines.append(f"- **執行耗時**：`{elapsed_sec:.1f}s`")
    lines.append(f"- **總結裁決**：**{verdict}**（通過 Gate 1–4 組合數：`{n_pass_14}`；通過全部 Gate 1–5 組合數：`{n_pass_all}`）")
    lines.append("")

    lines.append("## 1. 基準對照：`CTRL_BH`（5 年 Buy & Hold 2 口，含 `4 pt RT` 滑價＋稅費）")
    lines.append("")
    lines.append("| 合約 | 進場價 | 出場價 | 總毛點數 (pt/lot) | 2 口淨利 (NTD) | 最大回撤 (pt) | 2 口最大回撤 (NTD) | Net / MDD |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for b in bh_rows:
        lines.append(
            f"| {b['contract']} | {b['entry_price']:,.1f} | {b['exit_price']:,.1f} | {b['gross_points']:+,.1f} | {b['net_pnl_2lots']:+,.0f} | {b['mdd_pts']:,.1f} | {b['mdd_ntd_2lots']:,.0f} | {b['net_over_mdd']:.2f} |"
        )
    lines.append("")

    for contract in CONTRACTS:
        lines.append(f"## 2. SMC 16 組與 Donchian 8 組總表（合約：`{contract}`）")
        lines.append("")
        sub = summary_df[summary_df["contract"] == contract].copy()
        lines.append(
            "| Config | 筆數 (Pos) | 毛利/口 (pt) | Slip2 Net | Slip4 Net | Slip4 Rev | Slip6 Net | t_net | p_net | p_bonf | Blk10 Low | Net/MDD | exTop5 | 22-24 Net | +HY/10 | Gate1-4 | Go |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|"
        )
        for _, r in sub.iterrows():
            lines.append(
                f"| `{r['config_id']}` | {int(r['n_positions'])} | {r['mean_gross_pts_per_lot']:+.1f} | "
                f"{r['net_slip2_ohlc']:+,.0f} | {r['net_slip4_ohlc']:+,.0f} | {r['net_slip4_rev']:+,.0f} | "
                f"{r['net_slip6_ohlc']:+,.0f} | {r['t_stat_net']:+.2f} | {r['p_net']:.4f} | {r['p_bonf']:.4f} | "
                f"{r['blk10_low']:+,.0f} | {r['net_over_mdd_slip2']:.2f} | {r['net_ex_top5']:+,.0f} | "
                f"{r['net_2022_2024']:+,.0f} | {int(r['pos_half_years'])}/10 | "
                f"{'PASS' if r['gates1_to_4_pass'] else 'FAIL'} | {'GO' if r['overall_go'] else 'NO-GO'} |"
            )
        lines.append("")

    lines.append("## 3. 隨機進場對照組 `CTRL_RAND`（100 次隨機 50/50 LTF 市價進場，`ohlc`）")
    lines.append("")
    lines.append("| 目標配置 | 合約 | 實測筆數 | 實測 Slip2 Net | 實測 t_net | Random 平均筆數 | Random 平均 Net | Random 平均 t_net | p_vs_rand (Net) | p_vs_rand (t) | 顯著優於隨機 (<0.05) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    smc_all = summary_df[summary_df["family"] == "SMC"]
    smc_mxf = smc_all[smc_all["contract"] == "MXFR1"]
    for contract in CONTRACTS:
        smc_c = smc_all[smc_all["contract"] == contract]
        for cid in rand_target_cids:
            r = smc_c[smc_c["config_id"] == cid].iloc[0]
            st = rand_stats[(cid, contract)]
            beat = (st["p_vs_rand_net"] < 0.05) and (st["p_vs_rand_t"] < 0.05)
            lines.append(
                f"| `{cid}` | {contract} | {int(r['n_positions'])} | {r['net_slip2_ohlc']:+,.0f} | {r['t_stat_net']:+.2f} | "
                f"{st['rand_mean_npos']:.1f} | {st['rand_mean_net']:+,.0f} | {st['rand_mean_t']:+.2f} | "
                f"{st['p_vs_rand_net']:.4f} | {st['p_vs_rand_t']:.4f} | {'PASS' if beat else 'FAIL'} |"
            )
    lines.append("")

    lines.append("## 4. 半年度淨利分佈（`MXFR1`, `ohlc`, `slip=2.0` vs `slip=4.0` — 驗證目標 SMC Top 4 ＋ 最佳 Donchian）")
    lines.append("")
    top4_smc = (
        smc_mxf.sort_values("t_stat_net", ascending=False).head(4)["config_id"].tolist()
    )
    dc_mxf = summary_df[
        (summary_df["family"] == "CTRL_DONCHIAN") & (summary_df["contract"] == "MXFR1")
    ]
    top1_dc = dc_mxf.sort_values("t_stat_net", ascending=False).head(1)["config_id"].tolist()
    show_cids = top4_smc + top1_dc
    hy_sub = hy_df[
        (hy_df["contract"] == "MXFR1")
        & (hy_df["intrabar_path"] == "ohlc")
        & (hy_df["config_id"].isin(show_cids))
    ]
    lines.append("| Config | " + " | ".join(h[0] for h in HALF_YEARS) + " |")
    lines.append("|---|" + "|".join(["---:" for _ in HALF_YEARS]) + "|")
    for cid in show_cids:
        c_rows = hy_sub[hy_sub["config_id"] == cid].set_index("half_year")
        cells = []
        for h_label, _, _ in HALF_YEARS:
            if h_label in c_rows.index:
                row_h = c_rows.loc[h_label]
                cells.append(f"{row_h['net_slip2']:+,.0f} ({int(row_h['n_positions'])})")
            else:
                cells.append("0 (0)")
        lines.append(f"| `{cid}` | " + " | ".join(cells) + " |")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
