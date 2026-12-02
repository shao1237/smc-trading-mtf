import json
import queue
import threading
import time
import urllib.parse
import urllib.request
from typing import Optional
from smc_trader.config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
from smc_trader.logger import get_logger

logger = get_logger()

_TG_QUEUE: queue.Queue = queue.Queue(maxsize=200)
_WORKER_LOCK = threading.Lock()
_WORKER_THREAD: Optional[threading.Thread] = None
_STATE_COND = threading.Condition()
_PENDING_COUNT = 0


def _post_telegram_sync(text: str, target_chat_id: str) -> bool:
    """以同步 HTTP POST 發送單則 Telegram 通知。"""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": target_chat_id,
        "text": text,
        "parse_mode": "HTML"
    }

    try:
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            url,
            data=data,
            headers={'Content-Type': 'application/json'}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            response.read()
            logger.info(f"[Telegram] 訊息發送成功 | chat_id={target_chat_id}")
            return True
    except Exception as e:
        logger.error(f"[Telegram] 發送通知失敗 (chat_id={target_chat_id}): {str(e)}")
        return False


def _telegram_worker() -> None:
    """背景 daemon 執行緒，依序消費通知佇列避免阻塞下單與報價鎖。"""
    global _PENDING_COUNT
    while True:
        text, target_chat_id = _TG_QUEUE.get()
        try:
            _post_telegram_sync(text, target_chat_id)
        except Exception as e:
            logger.error(f"[Telegram] 背景發送工作執行緒例外: {e}")
        finally:
            _TG_QUEUE.task_done()
            with _STATE_COND:
                _PENDING_COUNT = max(0, _PENDING_COUNT - 1)
                if _PENDING_COUNT == 0:
                    _STATE_COND.notify_all()


def _ensure_worker_started() -> None:
    """確保背景發送 daemon 執行緒已啟動。"""
    global _WORKER_THREAD
    with _WORKER_LOCK:
        if _WORKER_THREAD is None or not _WORKER_THREAD.is_alive():
            _WORKER_THREAD = threading.Thread(
                target=_telegram_worker,
                name="telegram-sender-worker",
                daemon=True
            )
            _WORKER_THREAD.start()


def send_telegram_notification(text: str, chat_id: str = None, sync: bool = False) -> bool:
    """
    發送 Telegram 訊息至指定的 chat_id（若未傳入則預設使用 TELEGRAM_CHAT_ID）。
    預設改為放入有界背景佇列非同步發送，避免持有鎖定時阻塞 HTTP I/O；
    若需同步送出可傳入 sync=True。
    """
    global _PENDING_COUNT
    target_chat_id = chat_id if chat_id else TELEGRAM_CHAT_ID
    if not TELEGRAM_TOKEN or not target_chat_id:
        logger.warning("[Telegram] 未設定 TELEGRAM_TOKEN 或 chat_id，跳過發送。")
        return False

    if sync:
        return _post_telegram_sync(text, target_chat_id)

    _ensure_worker_started()
    with _STATE_COND:
        try:
            _TG_QUEUE.put_nowait((text, target_chat_id))
            _PENDING_COUNT += 1
            return True
        except queue.Full:
            logger.warning("[Telegram] 通知佇列已滿 (maxsize=200)，略過本次非同步發送。")
            return False


def flush_telegram_queue(timeout: float = 3.0) -> bool:
    """等待背景 Telegram 佇列清空，逾時回傳 False。"""
    deadline = time.monotonic() + max(0.0, timeout)
    with _STATE_COND:
        while _PENDING_COUNT > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            _STATE_COND.wait(timeout=remaining)
        return True
