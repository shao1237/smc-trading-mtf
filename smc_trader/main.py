import argparse
import os
import pandas as pd

from smc_trader.backtester import Backtester
from smc_trader.config import (
    CONTRACT_CODE,
    DEFAULT_PRESET,
    INITIAL_CAPITAL,
    SHIOAJI_API_KEY,
    SHIOAJI_SECRET_KEY,
    SHIOAJI_SIMULATION,
    get_preset_config,
    resolve_commission_for_contract,
    resolve_point_value_for_contract,
)
from smc_trader.data_provider import (
    MockDataProvider,
    ShioajiDataProvider,
    normalize_1m_timestamps,
    resample_timeframe,
)
from smc_trader.reporter import Reporter
from smc_trader.smc_detector import SMCDetector
from smc_trader.stats_validator import StatsValidator


def main():
    parser = argparse.ArgumentParser(description="SMC 統一多週期 (cand0 5M/1M 早盤 ＋ cand1/cand2 30M/5M 全天) 自動化回測系統")
    parser.add_argument(
        "--preset",
        type=str,
        default=DEFAULT_PRESET,
        help="策略模式切換: cand0 (舊版 5M/1M 早盤限價)、cand1 (30M/5M 單段 3.0R，預設) 或 cand2 (30M/5M 兩段 2.0R/4.8R)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="直接指定本地 1M CSV 檔案路徑進行回測（優先於 --mode）",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["mock", "shioaji"],
        default="mock",
        help="資料來源模式: mock (24H 模擬數據) 或 shioaji (永豐金 API)",
    )
    parser.add_argument("--start", type=str, default=None, help="回測開始日期 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="回測結束日期 (YYYY-MM-DD)")
    parser.add_argument("--contract", type=str, default=CONTRACT_CODE, help="合約代碼: MXFR1 (小台) 或 TMFR1 (微台)")
    parser.add_argument("--lots", type=int, default=None, help="每筆進場口數 (預設依 preset 為 2 口，可設 1 降風險)")
    parser.add_argument("--htf", type=int, default=None, help="覆寫大結構週期分鐘數 (預設 30)")
    parser.add_argument("--ltf", type=int, default=None, help="覆寫進場訊號週期分鐘數 (預設 5)")
    parser.add_argument("--rr", type=float, default=None, help="覆寫主要風險報酬比")
    parser.add_argument("--tp1-rr", type=float, default=None, help="覆寫第一階段停利風險報酬比")
    parser.add_argument("--entry-mode", type=str, choices=["limit", "market"], default=None)
    parser.add_argument("--sl-mode", type=str, choices=["single", "two_stage"], default=None)
    parser.add_argument("--tp-mode", type=str, choices=["single", "two_stage"], default=None)
    parser.add_argument("--min-signal-level", type=int, default=None)
    parser.add_argument("--sl-scale-mode", type=str, choices=["pct", "points"], default=None)
    parser.add_argument("--min-sl-pct", type=float, default=None, help="最小百分比止損 (預設 0.0015 = 0.15%%)")
    parser.add_argument("--max-sl-pct", type=float, default=None, help="最大百分比止損 (預設 0.0080 = 0.80%%)")
    parser.add_argument("--max-sl", type=float, default=None, help="最大止損點數硬上限")
    parser.add_argument("--intrabar-path", type=str, choices=["ohlc", "reverse_ohlc"], default="ohlc")
    parser.add_argument("--time-filter", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--isq", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--add-on", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--api-key", type=str, default=SHIOAJI_API_KEY)
    parser.add_argument("--secret-key", type=str, default=SHIOAJI_SECRET_KEY)
    parser.add_argument("--validate", action="store_true", help="啟用 MCPT / Bootstrap / WFA 統計檢定")
    parser.add_argument(
        "--stress-test",
        action="store_true",
        help="啟用路徑×滑價敏感度矩陣（ohlc / reverse_ohlc × 2/4/6/8/10 點單邊滑價 ＋ 損益兩平耐受點數）",
    )
    parser.add_argument("--num-tests", type=int, default=6)
    parser.add_argument("--vol-mult", type=float, default=None)
    parser.add_argument("--atr-mult", type=float, default=None)

    args = parser.parse_args()

    pcfg = get_preset_config(
        args.preset,
        htf_minutes=args.htf,
        ltf_minutes=args.ltf,
        default_rr=args.rr,
        tp1_rr=args.tp1_rr,
        entry_mode=args.entry_mode,
        sl_mode=args.sl_mode,
        tp_mode=args.tp_mode,
        min_signal_level=args.min_signal_level,
        sl_scale_mode=args.sl_scale_mode,
        min_sl_pct=args.min_sl_pct,
        max_sl_pct=args.max_sl_pct,
        max_sl_points=args.max_sl,
        order_lots=args.lots,
        time_filter=args.time_filter,
        isq_mode=args.isq,
        add_on_mode=args.add_on,
        volume_mult=args.vol_mult,
        atr_mult=args.atr_mult,
    )
    point_value = resolve_point_value_for_contract(args.contract)
    commission = resolve_commission_for_contract(args.contract)
    sl_desc = (
        f"pct {pcfg['min_sl_pct']*100:.2f}%~{pcfg['max_sl_pct']*100:.2f}%"
        if pcfg["sl_scale_mode"] == "pct"
        else f"points {pcfg['min_sl_points']:.0f}~{pcfg['max_sl_points']:.0f}pt"
    )

    print("=" * 70)
    print("       SMC + SNR 統一多週期自動化回測系統 (cand0 / cand1 / cand2)       ")
    print("=" * 70)
    print(f"生效 Preset : {pcfg['preset_name']} ({pcfg['label']})")
    print(f"結構週期    : {pcfg['htf_minutes']}M HTF / {pcfg['ltf_minutes']}M LTF (1M 逐棒撮合)")
    print(
        f"進場與出場  : {pcfg['entry_mode']} | SL={pcfg['sl_mode']} ({sl_desc}) | "
        f"TP={pcfg['tp_mode']} (TP1={pcfg['tp1_rr']}R / RR={pcfg['default_rr']}R)"
    )
    print(
        f"合約與口數  : {args.contract} ({point_value:.0f} NTD/點, 手續費 {commission:.0f} NTD/邊) "
        f"× {pcfg['order_lots']} 口 | 路徑: {args.intrabar_path}"
    )
    print("-" * 70)

    df_1m = None
    if args.csv:
        if not os.path.exists(args.csv):
            raise FileNotFoundError(f"找不到指定的 CSV 檔案: {args.csv}")
        print(f"正在讀取本地 CSV 歷史資料: {args.csv}")
        df_1m = normalize_1m_timestamps(pd.read_csv(args.csv))
        if args.start:
            df_1m = df_1m[df_1m["ts"] >= pd.Timestamp(args.start)]
        if args.end:
            df_1m = df_1m[df_1m["ts"] <= pd.Timestamp(args.end) + pd.Timedelta(days=1)]
        df_1m = df_1m.reset_index(drop=True)
    else:
        start_str = args.start or "2026-06-15"
        end_str = args.end or "2026-06-30"
        if args.mode == "shioaji":
            if not args.api_key or not args.secret_key:
                print("[警告] 未設定 Shioaji API 憑證，Fallback 至 MOCK 24H 模擬模式。")
                args.mode = "mock"
            else:
                try:
                    provider = ShioajiDataProvider(
                        api_key=args.api_key, secret_key=args.secret_key, simulation=SHIOAJI_SIMULATION
                    )
                    df_1m = provider.get_1m_data(start_date=start_str, end_date=end_str)
                except Exception as e:
                    print(f"[錯誤] Shioaji 資料撈取失敗: {e}，Fallback 至 MOCK 模式。")
                    args.mode = "mock"
        if args.mode == "mock":
            provider = MockDataProvider()
            df_1m = provider.get_1m_data(start_date=start_str, end_date=end_str)

    if df_1m is None or df_1m.empty:
        print("[嚴重錯誤] 無法獲取 1M K 線數據，程式終止。")
        return

    print(f"成功加載 1M 數據: 共 {len(df_1m):,} 根 ({df_1m['ts'].iloc[0]} ~ {df_1m['ts'].iloc[-1]})")

    htf_min = int(pcfg["htf_minutes"])
    ltf_min = int(pcfg["ltf_minutes"])
    df_htf = resample_timeframe(df_1m, minutes=htf_min, include_last_1m_ts=True)
    df_ltf = resample_timeframe(df_1m, minutes=ltf_min, include_last_1m_ts=True)
    print(f"多週期合成完畢: {htf_min}M 共 {len(df_htf):,} 根 | {ltf_min}M 共 {len(df_ltf):,} 根")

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
    df_1m_exec = detector.build_1m_execution_frame(
        df_1m, df_ltf_proc, ltf_minutes=ltf_min, skip_session_end=pcfg["skip_session_end"]
    )

    bt_kwargs = {
        "preset": pcfg["preset_name"],
        "htf_minutes": htf_min,
        "ltf_minutes": ltf_min,
        "initial_capital": INITIAL_CAPITAL,
        "point_value": point_value,
        "commission": commission,
        "default_rr": pcfg["default_rr"],
        "tp1_rr": pcfg["tp1_rr"],
        "max_pending_bars": pcfg["max_pending_bars"],
        "min_sl_points": pcfg["min_sl_points"],
        "max_sl_points": pcfg["max_sl_points"],
        "sl_scale_mode": pcfg["sl_scale_mode"],
        "min_sl_pct": pcfg["min_sl_pct"],
        "max_sl_pct": pcfg["max_sl_pct"],
        "time_filter": pcfg["time_filter"],
        "entry_mode": pcfg["entry_mode"],
        "sl_mode": pcfg["sl_mode"],
        "tp_mode": pcfg["tp_mode"],
        "isq_mode": pcfg["isq_mode"],
        "add_on_mode": pcfg["add_on_mode"],
        "order_lots": pcfg["order_lots"],
        "max_position_lots": pcfg["max_position_lots"],
        "min_signal_level": pcfg["min_signal_level"],
        "intrabar_path": args.intrabar_path,
    }
    backtester = Backtester(**bt_kwargs)
    trades, _ = backtester.run(df_1m_exec)
    print(f"回測執行完畢。總成交平倉腿數: {len(trades)} 筆")

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")
    os.makedirs(output_dir, exist_ok=True)
    reporter = Reporter(output_dir=output_dir)

    val_metrics = None
    val_img_path = None
    if args.validate:
        print("正在執行高階統計檢定 (MCPT, Bootstrap, WFA, Bonferroni)...")
        validator = StatsValidator(
            point_value=backtester.point_value,
            slippage=backtester.slippage,
            commission=backtester.commission,
        )
        boot_res = validator.run_bootstrap_ci(trades, num_bootstrap=2000)
        mcpt_res = validator.run_mcpt(trades, num_permutations=1000)
        bonf_res = validator.run_bonferroni(mcpt_res["p_value"], num_tests=args.num_tests)
        wfa_res = validator.run_walk_forward(
            df_1m,
            num_folds=3,
            backtester_kwargs=bt_kwargs,
            detector_kwargs={
                "htf_minutes": htf_min,
                "ltf_minutes": ltf_min,
                "swing_window_htf": pcfg["swing_window_htf"],
                "swing_window_ltf": pcfg["swing_window_ltf"],
                "volume_ma_period": pcfg["volume_ma_period"],
                "volume_mult": pcfg["volume_mult"],
                "atr_mult": pcfg["atr_mult"],
                "htf_buffer_scale_mode": pcfg["htf_buffer_scale_mode"],
                "pullback_buffer_atr_mult": pcfg["htf_buffer_atr_mult"],
                "htf_buffer_min_pct": pcfg["htf_buffer_min_pct"],
                "htf_buffer_max_pct": pcfg["htf_buffer_max_pct"],
                "pullback_buffer_min": pcfg["htf_buffer_min_pts"],
                "pullback_buffer_max": pcfg["htf_buffer_max_pts"],
                "cisd_time_filter": pcfg["cisd_time_filter"],
                "skip_session_end": pcfg["skip_session_end"],
            },
        )
        bt_reverse = Backtester(**{**bt_kwargs, "intrabar_path": "reverse_ohlc"})
        bt_reverse.run(df_1m_exec)
        reverse_ohlc_pnl = round(float(bt_reverse.balance - bt_reverse.initial_capital), 2)

        val_metrics = {
            "mcpt": mcpt_res,
            "bootstrap": boot_res,
            "bonferroni": bonf_res,
            "wfa": wfa_res,
            "conservative_reverse_ohlc_pnl": reverse_ohlc_pnl,
        }
        val_img_path = reporter.plot_validation_charts(
            mcpt_dist=mcpt_res["distribution"],
            real_profit=mcpt_res["real_profit"],
            p_value=mcpt_res["p_value"],
            bootstrap_dist=boot_res["distribution"],
            low_ci=boot_res["low_ci"],
            high_ci=boot_res["high_ci"],
            filename=f"validation_charts_{pcfg['preset_name']}.png",
        )

    equity_curve = [{"ts": df_1m_exec["ts"].iloc[0], "equity": INITIAL_CAPITAL, "balance": INITIAL_CAPITAL}]
    for t in trades:
        equity_curve.append({"ts": t["exit_time"], "equity": t["balance_after"], "balance": t["balance_after"]})

    metrics = reporter.calculate_metrics(trades, equity_curve, INITIAL_CAPITAL)
    equity_img_path = reporter.plot_equity_curve(
        equity_curve, filename=f"equity_curve_{pcfg['preset_name']}.png"
    )
    report_html_path = reporter.generate_html_report(
        metrics,
        trades,
        equity_img_path,
        validation_metrics=val_metrics,
        validation_filepath=val_img_path,
        filename=f"report_{pcfg['preset_name']}.html",
    )

    print("=" * 70)
    print(f"                 回測結果摘要 [{pcfg['preset_name'].upper()}]                 ")
    print("=" * 70)
    print(f"初始資金 : {INITIAL_CAPITAL:,.0f} NTD")
    print(f"期末淨值 : {metrics['ending_equity']:,.0f} NTD")
    print(f"淨損益   : {metrics['net_profit']:+,.0f} NTD")
    print(
        f"總交易數 : {metrics['total_trades']} 筆母倉位 / {len(trades)} 筆平倉腿 "
        f"(獲利: {metrics['total_wins']} 筆, 虧損: {metrics['total_losses']} 筆)"
    )
    print(f"勝率     : {metrics['win_rate']}%")
    print(f"平均 R:R : {metrics['avg_rr']}")
    print(f"獲利因子 : {metrics['profit_factor']}")
    print(f"最大回撤 : {metrics['max_drawdown_pct']}%")
    if val_metrics:
        print("-" * 70)
        print(
            f"MCPT p-value (Net) : {val_metrics['mcpt']['p_value']} "
            f"(通過: {val_metrics['mcpt']['passed']}) | "
            f"t_net={val_metrics['mcpt'].get('t_stat_net', 0.0):.2f} | "
            f"gross_only_p={val_metrics['mcpt'].get('p_value_gross', 'N/A')}"
        )
        print(
            f"Bonferroni 校正    : {val_metrics['bonferroni']['adjusted_alpha']} "
            f"(N={val_metrics['bonferroni']['num_tests']}, 通過: {val_metrics['bonferroni']['passed']})"
        )
        print(f"Walk-Forward (WFE) : {val_metrics['wfa']['wfe']}% (通過: {val_metrics['wfa']['passed']})")
        print(
            f"Bootstrap 95% CI   : [{val_metrics['bootstrap']['low_ci']}, "
            f"{val_metrics['bootstrap']['high_ci']}] (通過: {val_metrics['bootstrap']['passed']})"
        )
        print(f"保守路徑 (rev_ohlc): {val_metrics['conservative_reverse_ohlc_pnl']:+,.0f} NTD")
    print("=" * 70)
    print(f"HTML 報告: {report_html_path}")

    if args.stress_test:
        print("\n" + "=" * 70)
        print("      成本與 K 棒路徑敏感度壓力測試 (Path × 單邊滑價點數)      ")
        print("=" * 70)
        print(f"{'路徑':<14} | {'滑價(點/邊)':>10} | {'淨損益 (NTD)':>15} | {'平倉腿數':>8} | {'耐受額外滑價':>12}")
        print("-" * 70)
        for path in ("ohlc", "reverse_ohlc"):
            base_pnl = None
            base_extra = 0.0
            for slip in (2.0, 4.0, 6.0, 8.0, 10.0):
                bt_st = Backtester(**{**bt_kwargs, "intrabar_path": path, "slippage": slip})
                st_trades, _ = bt_st.run(df_1m_exec)
                net = float(bt_st.balance - bt_st.initial_capital)
                tot_qty = sum(int(t["qty"]) for t in st_trades)
                if slip == 2.0:
                    base_pnl = net
                    base_extra = (base_pnl / (tot_qty * 2.0 * point_value)) if tot_qty > 0 else 0.0
                extra_str = f"{base_extra:+.2f} pt/side" if slip == 2.0 else "-"
                print(
                    f"{path:<14} | {slip:>10.1f} | {net:>+15,.0f} | {len(st_trades):>8d} | {extra_str:>12}"
                )
        print("=" * 70)


if __name__ == "__main__":
    main()
