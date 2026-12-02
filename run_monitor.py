import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from smc_trader.config import (
    CONTRACT_CODE,
    DEFAULT_PRESET,
    SHIOAJI_API_KEY,
    SHIOAJI_SECRET_KEY,
    normalize_preset_name,
)

# 先解析 CLI 參數並設定 SMC_LOG_MODE，讓不同 (mode, preset, contract) 的日誌檔自動隔離
parser = argparse.ArgumentParser(description="SMC 統一多週期 (cand0 5M/1M 早盤 ＋ cand1/cand2 30M/5M 全天) 即時監控下單系統")
parser.add_argument(
    "--preset",
    type=str,
    default=DEFAULT_PRESET,
    help="策略模式切換: cand0 (舊版 5M/1M 早盤限價)、cand1 (30M/5M 單段 3.0R，預設) 或 cand2 (30M/5M 兩段 2.0R/4.8R)",
)
parser.add_argument(
    "--mode",
    type=str,
    choices=["mock", "shioaji"],
    default="mock",
    help="監控模式: mock (加速模擬) 或 shioaji (真實/模擬 API 即時行情訂閱)",
)
parser.add_argument("--contract", type=str, default=CONTRACT_CODE, help="期貨合約: MXFR1 (小台) 或 TMFR1 (微台)")
parser.add_argument("--lots", type=int, default=None, help="每筆進場口數 (預設 2 口，可設 1 降風險)")
parser.add_argument("--htf", type=int, default=None, help="覆寫大結構週期分鐘數 (預設 30)")
parser.add_argument("--ltf", type=int, default=None, help="覆寫進場週期分鐘數 (預設 5)")
parser.add_argument("--api-key", type=str, default=SHIOAJI_API_KEY, help="Shioaji API Key")
parser.add_argument("--secret-key", type=str, default=SHIOAJI_SECRET_KEY, help="Shioaji Secret Key")
parser.add_argument("--entry-mode", type=str, choices=["limit", "market"], default=None)
parser.add_argument("--sl-mode", type=str, choices=["single", "two_stage"], default=None)
parser.add_argument("--tp-mode", type=str, choices=["single", "two_stage"], default=None)
parser.add_argument("--rr", type=float, default=None, help="覆寫主要風險報酬比")
parser.add_argument("--tp1-rr", type=float, default=None, help="覆寫第一階段停利風險報酬比")
parser.add_argument("--min-signal-level", type=int, default=None)
parser.add_argument("--sl-scale-mode", type=str, choices=["pct", "points"], default=None)
parser.add_argument("--min-sl-pct", type=float, default=None)
parser.add_argument("--max-sl-pct", type=float, default=None)
parser.add_argument("--time-filter", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--isq", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--add-on", action=argparse.BooleanOptionalAction, default=None)

args = parser.parse_args()
canonical_preset = normalize_preset_name(args.preset)
contract_tag = str(args.contract or CONTRACT_CODE).strip().lower()
os.environ["SMC_LOG_MODE"] = f"{args.mode}_{canonical_preset}_{contract_tag}"

from smc_trader.logger import get_logger, log_separator
from smc_trader.monitor import LiveMonitor

logger = get_logger()


def main():
    if args.mode == "shioaji" and (not args.api_key or not args.secret_key):
        logger.error("未設定 Shioaji API Key 或 Secret Key，拒絕退回 mock 模式，請補齊憑證後重試。")
        sys.exit(1)

    monitor = LiveMonitor(
        preset=canonical_preset,
        mode=args.mode,
        api_key=args.api_key,
        secret_key=args.secret_key,
        contract_code=args.contract,
        htf_minutes=args.htf,
        ltf_minutes=args.ltf,
        time_filter=args.time_filter,
        entry_mode=args.entry_mode,
        sl_mode=args.sl_mode,
        tp_mode=args.tp_mode,
        isq_mode=args.isq,
        add_on_mode=args.add_on,
        tp1_rr=args.tp1_rr,
        default_rr=args.rr,
        min_sl_pct=args.min_sl_pct,
        max_sl_pct=args.max_sl_pct,
        sl_scale_mode=args.sl_scale_mode,
        order_lots=args.lots,
        min_signal_level=args.min_signal_level,
    )

    sl_desc = (
        f"{monitor.min_sl_pct*100:.2f}%~{monitor.max_sl_pct*100:.2f}%"
        if monitor.sl_scale_mode == "pct"
        else f"{monitor.min_sl_points:.0f}~{monitor.max_sl_points:.0f}pt"
    )
    logger.info(
        f"SMC-MTF 監控系統啟動 | preset={monitor.preset} ({monitor.preset_label}) | "
        f"mode={monitor.mode} | contract={monitor.contract_code} ({monitor.point_value:.0f} NTD/pt, comm={monitor.commission:.0f}) | "
        f"TF={monitor.htf_minutes}M/{monitor.ltf_minutes}M | entry={monitor.entry_mode} | "
        f"sl={monitor.sl_mode}({monitor.sl_scale_mode} {sl_desc}) | "
        f"tp={monitor.tp_mode}(tp1={monitor.tp1_rr}R, rr={monitor.default_rr}R) | lots={monitor.order_lots}"
    )
    log_separator()

    monitor.run()


if __name__ == "__main__":
    main()
