import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from smc_trader.reconciler import format_reconcile_markdown, reconcile_live_vs_backtest


def main() -> int:
    parser = argparse.ArgumentParser(description="SMC-MTF 實盤（模擬）日誌 vs 同期間歷史回測逐筆對帳工具")
    parser.add_argument("--log", required=True, help="LiveMonitor 日誌檔路徑 (例如 logs/monitor_20261203_shioaji_cand2.log)")
    parser.add_argument("--csv", default=None, help="對應之 1M 歷史 CSV 路徑（省略時自動搜尋 data_cache 最新快取）")
    parser.add_argument("--preset", default=None, help="覆寫策略 Preset (cand0 / cand1 / cand2)")
    parser.add_argument("--contract", default=None, help="覆寫合約代碼 (MXFR1 / TMFR1)")
    parser.add_argument("--tolerance", type=float, default=5.0, help="進場時間配對容許分鐘數 (預設 5 分鐘)")
    parser.add_argument("--output", default=None, help="將 Markdown 對帳報告輸出至指定檔案路徑")
    args = parser.parse_args()

    res = reconcile_live_vs_backtest(
        log_path=args.log,
        csv_path=args.csv,
        preset=args.preset,
        contract_code=args.contract,
        match_tolerance_minutes=args.tolerance,
    )
    report_md = format_reconcile_markdown(res)
    print(report_md)

    if args.output:
        out_path = os.path.abspath(args.output)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report_md)
        print(f"\n[對帳報告已輸出]: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
