import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from smc_trader.backtester import Backtester
from smc_trader.config import (
    INITIAL_CAPITAL,
    get_preset_config,
    resolve_commission_for_contract,
    resolve_point_value_for_contract,
)
from smc_trader.data_provider import normalize_1m_timestamps, resample_timeframe
from smc_trader.smc_detector import SMCDetector

DEFAULT_CSV = os.path.join(
    PROJECT_ROOT, "data_cache", "shioaji_TXFR1_2025-01-01_2026-11-26.csv"
)

GOLDEN_CASES: List[Tuple[str, str, str, str]] = [
    ("cand0_mxfr1_ohlc", "cand0", "MXFR1", "ohlc"),
    ("cand0_mxfr1_reverse_ohlc", "cand0", "MXFR1", "reverse_ohlc"),
    ("cand1_mxfr1_ohlc", "cand1", "MXFR1", "ohlc"),
    ("cand1_mxfr1_reverse_ohlc", "cand1", "MXFR1", "reverse_ohlc"),
    ("cand2_mxfr1_ohlc", "cand2", "MXFR1", "ohlc"),
    ("cand2_mxfr1_reverse_ohlc", "cand2", "MXFR1", "reverse_ohlc"),
    ("cand1_tmfr1_ohlc", "cand1", "TMFR1", "ohlc"),
]


def _canonical_trade_row(trade: Dict[str, Any]) -> List[Any]:
    return [
        int(trade["position_id"]),
        str(pd.Timestamp(trade["entry_time"])),
        repr(float(trade["entry_price"])),
        str(pd.Timestamp(trade["exit_time"])),
        repr(float(trade["exit_price"])),
        str(trade["exit_type"]),
        int(trade["qty"]),
        repr(float(trade["pnl"])),
    ]


def _run_case(
    df_1m: pd.DataFrame,
    exec_cache: Dict[str, pd.DataFrame],
    preset: str,
    contract: str,
    intrabar_path: str,
) -> Tuple[Dict[str, Any], List[List[Any]]]:
    pcfg = get_preset_config(preset)
    htf_min = int(pcfg["htf_minutes"])
    ltf_min = int(pcfg["ltf_minutes"])

    if preset not in exec_cache:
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
        df_ltf_proc = detector.process_ltf_signals(
            df_ltf, df_htf_proc, htf_minutes=htf_min, ltf_minutes=ltf_min
        )
        exec_cache[preset] = detector.build_1m_execution_frame(
            df_1m,
            df_ltf_proc,
            ltf_minutes=ltf_min,
            skip_session_end=pcfg["skip_session_end"],
        )

    df_exec = exec_cache[preset]
    point_value = resolve_point_value_for_contract(contract)
    commission = resolve_commission_for_contract(contract)

    bt = Backtester(
        preset=pcfg["preset_name"],
        htf_minutes=htf_min,
        ltf_minutes=ltf_min,
        initial_capital=INITIAL_CAPITAL,
        point_value=point_value,
        commission=commission,
        default_rr=pcfg["default_rr"],
        tp1_rr=pcfg["tp1_rr"],
        max_pending_bars=pcfg["max_pending_bars"],
        min_sl_points=pcfg["min_sl_points"],
        max_sl_points=pcfg["max_sl_points"],
        sl_scale_mode=pcfg["sl_scale_mode"],
        min_sl_pct=pcfg["min_sl_pct"],
        max_sl_pct=pcfg["max_sl_pct"],
        time_filter=pcfg["time_filter"],
        entry_mode=pcfg["entry_mode"],
        sl_mode=pcfg["sl_mode"],
        tp_mode=pcfg["tp_mode"],
        isq_mode=pcfg["isq_mode"],
        add_on_mode=pcfg["add_on_mode"],
        order_lots=pcfg["order_lots"],
        max_position_lots=pcfg["max_position_lots"],
        min_signal_level=pcfg["min_signal_level"],
        intrabar_path=intrabar_path,
    )
    trades, _ = bt.run(df_exec)
    canonical_rows = [_canonical_trade_row(t) for t in trades]
    payload = json.dumps(canonical_rows, separators=(",", ":"), ensure_ascii=False)
    trades_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    net_pnl = float(bt.balance - INITIAL_CAPITAL)
    summary = {
        "preset": preset,
        "contract": contract,
        "intrabar_path": intrabar_path,
        "net_pnl": net_pnl,
        "net_pnl_repr": repr(net_pnl),
        "total_legs": len(trades),
        "trades_sha256": trades_sha256,
    }
    return summary, canonical_rows


def _sidecar_trades_path(baseline_path: str) -> str:
    root, ext = os.path.splitext(baseline_path)
    return f"{root}.trades{ext or '.json'}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Golden baseline snapshot writer & checker")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="1M CSV path")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", metavar="PATH", help="Write golden snapshot JSON")
    group.add_argument("--check", metavar="PATH", help="Check current output against golden snapshot JSON")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"[ERROR] CSV not found: {args.csv}", file=sys.stderr)
        return 1

    df_1m = normalize_1m_timestamps(pd.read_csv(args.csv))
    exec_cache: Dict[str, pd.DataFrame] = {}

    results: Dict[str, Any] = {}
    all_rows: Dict[str, List[List[Any]]] = {}
    for name, preset, contract, path in GOLDEN_CASES:
        summary, rows = _run_case(df_1m, exec_cache, preset, contract, path)
        results[name] = summary
        all_rows[name] = rows
        print(
            f"[{name}] legs={summary['total_legs']} | net_pnl={summary['net_pnl']:+,.2f} | "
            f"sha256={summary['trades_sha256'][:12]}"
        )

    if args.write:
        out_path = os.path.abspath(args.write)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"cases": results}, f, indent=2, ensure_ascii=False)
        sidecar = _sidecar_trades_path(out_path)
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, separators=(",", ":"), ensure_ascii=False)
        print(f"[GOLDEN WRITE] Saved {len(results)} cases to {out_path}")
        return 0

    chk_path = os.path.abspath(args.check)
    with open(chk_path, "r", encoding="utf-8") as f:
        expected_doc = json.load(f)
    expected_cases = expected_doc.get("cases", {})
    sidecar = _sidecar_trades_path(chk_path)
    expected_rows_doc = {}
    if os.path.exists(sidecar):
        with open(sidecar, "r", encoding="utf-8") as f:
            expected_rows_doc = json.load(f)

    failed = False
    for name, _, _, _ in GOLDEN_CASES:
        cur = results[name]
        exp = expected_cases.get(name)
        if exp is None:
            print(f"[FAIL] Missing case {name} in baseline", file=sys.stderr)
            failed = True
            continue
        if (
            cur["net_pnl_repr"] != exp["net_pnl_repr"]
            or cur["total_legs"] != exp["total_legs"]
            or cur["trades_sha256"] != exp["trades_sha256"]
        ):
            failed = True
            print(f"[FAIL] Golden mismatch on {name}!", file=sys.stderr)
            print(
                f"  Expected: legs={exp['total_legs']}, net_pnl={exp['net_pnl_repr']}, sha256={exp['trades_sha256']}",
                file=sys.stderr,
            )
            print(
                f"  Actual  : legs={cur['total_legs']}, net_pnl={cur['net_pnl_repr']}, sha256={cur['trades_sha256']}",
                file=sys.stderr,
            )
            exp_rows = expected_rows_doc.get(name, [])
            cur_rows = all_rows[name]
            for idx in range(max(len(exp_rows), len(cur_rows))):
                er = exp_rows[idx] if idx < len(exp_rows) else None
                cr = cur_rows[idx] if idx < len(cur_rows) else None
                if er != cr:
                    print(f"  First diff at trade idx {idx}:", file=sys.stderr)
                    print(f"    expected={er}", file=sys.stderr)
                    print(f"    actual  ={cr}", file=sys.stderr)
                    break

    if failed:
        return 1
    print(f"[GOLDEN CHECK OK] All {len(GOLDEN_CASES)} cases match 100% (0.00 NTD diff).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
