import datetime
import json
import os
import tempfile
import threading
from typing import Any, Dict, Optional

from smc_trader.config import TELEGRAM_SETTLEMENT_CHAT_ID, TELEGRAM_SIGNAL_CHAT_ID
from smc_trader.logger import get_logger
from smc_trader.telegram_sender import flush_telegram_queue, send_telegram_notification

logger = get_logger()


class BalanceLedger:
    """依 (mode, preset, contract) 原子性維護實盤／模擬餘額 JSON 帳本，讀取異常時絕不歸零覆蓋。"""

    def __init__(self, balance_file: str, lock: Optional[threading.RLock] = None):
        self.balance_file = balance_file
        self._lock = lock or threading.RLock()

    @staticmethod
    def atomic_write_json(path: str, data: Dict[str, Any]) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".bal_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def init_balance_file(self) -> None:
        with self._lock:
            try:
                os.makedirs(os.path.dirname(self.balance_file), exist_ok=True)
                if not os.path.exists(self.balance_file):
                    self.atomic_write_json(self.balance_file, {"equity": 0.0, "last_update": ""})
                    logger.info(f"已建立獨立餘額檔 ({os.path.basename(self.balance_file)})，初始值 0")
                else:
                    with open(self.balance_file, "r", encoding="utf-8") as f:
                        json.load(f)
            except Exception as e:
                logger.error(f"檢查/初始化餘額檔失敗 ({self.balance_file})，保留原檔不歸零: {e}")

    def get_balance(self) -> float:
        with self._lock:
            if not os.path.exists(self.balance_file):
                return 0.0
            with open(self.balance_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return float(data.get("equity", 0.0))

    def update_balance(self, pnl: float) -> None:
        with self._lock:
            try:
                current = self.get_balance()
            except Exception as e:
                logger.error(f"❌ 讀取餘額檔失敗，中止寫入以保護歷史餘額不被歸零 ({e})")
                return
            new_balance = current + pnl
            self.atomic_write_json(
                self.balance_file,
                {"equity": new_balance, "last_update": datetime.datetime.now().isoformat()},
            )
            logger.info(f"餘額更新: {current:+,.0f} -> {new_balance:+,.0f} NTD (本次 {pnl:+,.0f})")


class TradeNotifier:
    """負責組裝並派發 Telegram 與日誌系統的交易訊號、開倉、分批與最終結算戰報。"""

    def send_signal_alert(self, text: str) -> None:
        send_telegram_notification(text, chat_id=TELEGRAM_SIGNAL_CHAT_ID)

    def send_settlement_alert(self, text: str) -> None:
        send_telegram_notification(text, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

    def send_open_report(
        self,
        contract_label: str,
        preset: str,
        direction: str,
        fill_price: float,
        sl: float,
        tp1: float,
        tp2: float,
        tp_mode: str,
        lots: int,
    ) -> None:
        dir_label = "多單買進" if direction == "LONG" else "空單賣出"
        dt_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        e_int = int(round(float(fill_price)))
        sl_int = int(round(float(sl)))
        if tp_mode == "single":
            tp_int = int(round(float(tp2)))
            tp_label = "目標 TP"
        else:
            tp_int = int(round(float(tp1)))
            tp_label = "目標 TP1"

        open_msg = (
            f"🆕 <b>[SMC-MTF 開倉戰報 - {contract_label} ({preset})]</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>成交時間</b>：{dt_str}\n"
            f"<b>交易方向</b>：{direction} ({dir_label})\n"
            f"<b>成交價格</b>：<code>{e_int}</code>\n"
            f"<b>設定 SL</b>：<code>{sl_int}</code>｜<b>{tp_label}</b>：<code>{tp_int}</code>\n"
            f"<b>委託口數</b>：{lots} 口"
        )
        send_telegram_notification(open_msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

    def send_sl_report(
        self,
        stage_type: str,
        contract_label: str,
        preset: str,
        direction: str,
        reason: str,
        entry_p: float,
        exit_price: float,
        req_lots: int,
        net_pnl: float,
        net_pts: float,
        balance_str: str,
    ) -> None:
        dt_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dir_label = "多單 (LONG)" if direction == "LONG" else "空單 (SHORT)"
        stage_name = "停損出場" if stage_type == "SL" else "分批停損 (SL1)"
        msg = (
            f"🛑 <b>[SMC-MTF 平倉戰報 - {stage_name}]</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>交易標的</b>：{contract_label} ({preset})\n"
            f"<b>交易方向</b>：{dir_label}\n"
            f"<b>平倉時間</b>：{dt_str}\n"
            f"<b>平倉原因</b>：{reason}\n\n"
            f"<b>真實進場價</b>：<code>{int(round(entry_p))}</code>\n"
            f"<b>真實平倉價</b>：<code>{int(round(exit_price))}</code>\n"
            f"<b>平倉部位</b>：{req_lots} 口\n"
            f"<b>本次盈虧</b>：<code>{net_pnl:+,.0f} NTD</code> ({net_pts:+.1f} 點)\n\n"
            f"💰 <b>帳戶實時餘額</b>：<code>{balance_str}</code>"
        )
        logger.signal(f"平倉戰報 ({stage_name}): {net_pnl:+,.0f} NTD")
        send_telegram_notification(msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

    def send_tp1_report(
        self,
        contract_label: str,
        preset: str,
        direction: str,
        reason: str,
        entry_p: float,
        exit_price: float,
        req_lots: int,
        net_pnl: float,
        status_line: str,
        balance_str: str,
    ) -> None:
        dt_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dir_label = "多單 (LONG)" if direction == "LONG" else "空單 (SHORT)"
        msg = (
            f"🎉 <b>[SMC-MTF 平倉戰報 - 部分停利]</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>交易標的</b>：{contract_label} ({preset})\n"
            f"<b>交易方向</b>：{dir_label}\n"
            f"<b>平倉時間</b>：{dt_str}\n"
            f"<b>平倉原因</b>：{reason}\n\n"
            f"<b>真實進場價</b>：<code>{int(round(entry_p))}</code>\n"
            f"<b>真實平倉價</b>：<code>{int(round(exit_price))}</code>\n"
            f"<b>平倉部位</b>：{req_lots} 口\n"
            f"<b>本次盈虧</b>：<code>{net_pnl:+,.0f} NTD</code>\n\n"
            f"{status_line}"
            f"💰 <b>帳戶實時餘額</b>：<code>{balance_str}</code>"
        )
        logger.signal(f"平倉戰報 (TP1): {net_pnl:+,.0f} NTD")
        send_telegram_notification(msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

    def send_final_report(
        self,
        contract_label: str,
        preset: str,
        direction: str,
        reason: str,
        entry_p: float,
        exit_price: float,
        req_lots: int,
        net_pnl: float,
        tot_pnl: float,
        balance_str: str,
    ) -> None:
        dt_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dir_label = "多單 (LONG)" if direction == "LONG" else "空單 (SHORT)"
        msg = (
            f"🎯 <b>[SMC-MTF 平倉戰報 - 最終結算]</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>交易標的</b>：{contract_label} ({preset})\n"
            f"<b>交易方向</b>：{dir_label}\n"
            f"<b>平倉時間</b>：{dt_str}\n"
            f"<b>平倉原因</b>：{reason}\n\n"
            f"<b>真實進場價</b>：<code>{int(round(entry_p))}</code>\n"
            f"<b>真實平倉價</b>：<code>{int(round(exit_price))}</code>\n"
            f"<b>平倉部位</b>：{req_lots} 口\n"
            f"<b>後半段損益</b>：<code>{net_pnl:+,.0f} NTD</code>\n\n"
            f"🏆 <b>該單總損益</b>：<code>{tot_pnl:+,.0f} NTD</code>\n"
            f"💰 <b>帳戶實時餘額</b>：<code>{balance_str}</code>"
        )
        logger.signal(f"平倉戰報 (最終): {tot_pnl:+,.0f} NTD")
        send_telegram_notification(msg, chat_id=TELEGRAM_SETTLEMENT_CHAT_ID)

    def flush(self, timeout: float = 2.0) -> None:
        flush_telegram_queue(timeout=timeout)
