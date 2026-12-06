import datetime
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shioaji as sj
import shioaji.constant as sc

import smc_trader.config as _cfg
from smc_trader.broker_shioaji import (
    ShioajiBroker,
    extract_order_id,
    extract_trade_id,
    is_order_rejected_or_cancelled,
    normalize_action,
)
from smc_trader.config import (
    CONTRACT_CODE,
    DEFAULT_PRESET,
    ENTRY_WINDOW_END,
    ENTRY_WINDOW_START,
    FUTURES_TAX_RATE,
    INTRADAY_EXIT_END,
    INTRADAY_EXIT_START,
    MAX_GAP_FILTER_POINTS,
    SLIPPAGE_POINTS,
    get_preset_config,
    resolve_commission_for_contract,
    resolve_point_value_for_contract,
)
from smc_trader.data_provider import (
    compute_bar_close_ts,
    is_session_closing_bar,
    normalize_1m_timestamps,
    resample_timeframe,
)
from smc_trader.engine import (
    EngineRuleConfig,
    aligned_entry_signal,
    display_signal,
    entry_block_reason,
    runner_reverse_flags,
    stop_hit_range as _engine_stop_hit_range,
    target_hit_range as _engine_target_hit_range,
)
from smc_trader.history_store import (
    HistoryStore,
    is_off_hours,
    is_txf_trading_time,
)
from smc_trader.logger import get_logger
from smc_trader.notifier import BalanceLedger, TradeNotifier
from smc_trader.risk import calculate_futures_pnl, compute_sl_tp_levels, resolve_sl_bounds
from smc_trader.smc_detector import SMCDetector

C_GREEN = "\033[92m"
C_RED = "\033[91m"
C_YELLOW = "\033[93m"
C_CYAN = "\033[96m"
C_BOLD = "\033[1m"
C_RESET = "\033[0m"

ROUNDTRIP_SLIPPAGE_PTS = SLIPPAGE_POINTS * 2

logger = get_logger()


class LiveMonitor:
    """多週期 (cand0 / cand1 / cand2) 即時監控與下單協調器。

    職責分工：
    - HistoryStore: 1M 滾動快取、K 線缺口回補、原子存檔與盤時判定
    - ShioajiBroker: 連線、合約解析 (含防 TXF 鎖定)、跨合約回報隔離與重試下單
    - BalanceLedger / TradeNotifier: 餘額帳本與 Telegram 戰報
    - engine.py / risk.py: 與 Backtester 共用之純函式策略與損益狀態機
    """

    def __init__(
        self,
        preset: str = DEFAULT_PRESET,
        mode: str = "mock",
        api_key: str = "",
        secret_key: str = "",
        contract_code: Optional[str] = None,
        htf_minutes: Optional[int] = None,
        ltf_minutes: Optional[int] = None,
        time_filter: Optional[bool] = None,
        entry_mode: Optional[str] = None,
        sl_mode: Optional[str] = None,
        tp_mode: Optional[str] = None,
        isq_mode: Optional[bool] = None,
        add_on_mode: Optional[bool] = None,
        tp1_rr: Optional[float] = None,
        default_rr: Optional[float] = None,
        max_pending_bars: Optional[int] = None,
        min_sl_points: Optional[float] = None,
        max_sl_points: Optional[float] = None,
        sl_scale_mode: Optional[str] = None,
        min_sl_pct: Optional[float] = None,
        max_sl_pct: Optional[float] = None,
        order_lots: Optional[int] = None,
        max_position_lots: Optional[int] = None,
        min_signal_level: Optional[int] = None,
        skip_session_end: Optional[bool] = None,
        cisd_time_filter: Optional[bool] = None,
        balance_file: Optional[str] = None,
        rolling_cache_file: Optional[str] = None,
        tick_exit_enabled: bool = True,
        commission: Optional[float] = None,
    ):
        pcfg = get_preset_config(
            preset,
            htf_minutes=htf_minutes,
            ltf_minutes=ltf_minutes,
            time_filter=time_filter,
            entry_mode=entry_mode,
            sl_mode=sl_mode,
            tp_mode=tp_mode,
            isq_mode=isq_mode,
            add_on_mode=add_on_mode,
            tp1_rr=tp1_rr,
            default_rr=default_rr,
            max_pending_bars=max_pending_bars,
            min_sl_points=min_sl_points,
            max_sl_points=max_sl_points,
            sl_scale_mode=sl_scale_mode,
            min_sl_pct=min_sl_pct,
            max_sl_pct=max_sl_pct,
            order_lots=order_lots,
            max_position_lots=max_position_lots,
            min_signal_level=min_signal_level,
            skip_session_end=skip_session_end,
            cisd_time_filter=cisd_time_filter,
        )

        self.preset = pcfg["preset_name"]
        self.preset_label = pcfg["label"]
        self.htf_minutes = int(pcfg["htf_minutes"])
        self.ltf_minutes = int(pcfg["ltf_minutes"])

        self.time_filter = bool(pcfg["time_filter"])
        start_h, start_m = map(int, ENTRY_WINDOW_START.split(":"))
        end_h, end_m = map(int, ENTRY_WINDOW_END.split(":"))
        self.entry_start_sec = (start_h * 60 + start_m) * 60
        self.entry_end_sec = (end_h * 60 + end_m) * 60
        exit_start_h, exit_start_m = map(int, INTRADAY_EXIT_START.split(":"))
        exit_end_h, exit_end_m = map(int, INTRADAY_EXIT_END.split(":"))
        self.isq_start_sec = (exit_start_h * 60 + exit_start_m) * 60
        self.isq_end_sec = (exit_end_h * 60 + exit_end_m) * 60

        self.entry_mode = str(pcfg["entry_mode"])
        self.sl_mode = str(pcfg["sl_mode"])
        self.tp_mode = str(pcfg["tp_mode"])
        self.isq_mode = bool(pcfg["isq_mode"])
        self.add_on_mode = bool(pcfg["add_on_mode"])
        self.tick_exit_enabled = bool(tick_exit_enabled)

        self.tp1_rr = float(pcfg["tp1_rr"])
        self.default_rr = float(pcfg["default_rr"])
        self.max_pending_bars = int(pcfg["max_pending_bars"])
        self.min_sl_points = float(pcfg["min_sl_points"])
        self.max_sl_points = float(pcfg["max_sl_points"])
        self.sl_scale_mode = str(pcfg["sl_scale_mode"])
        self.min_sl_pct = float(pcfg["min_sl_pct"])
        self.max_sl_pct = float(pcfg["max_sl_pct"])
        self.order_lots = int(pcfg["order_lots"])
        self.max_position_lots = int(pcfg["max_position_lots"])
        self.min_signal_level = int(pcfg["min_signal_level"])
        self.skip_session_end = bool(pcfg["skip_session_end"])
        self.cisd_time_filter = bool(pcfg["cisd_time_filter"])
        self.rule_cfg = EngineRuleConfig(
            htf_minutes=self.htf_minutes,
            ltf_minutes=self.ltf_minutes,
            entry_mode=self.entry_mode,
            sl_mode=self.sl_mode,
            tp_mode=self.tp_mode,
            isq_mode=self.isq_mode,
            time_filter=self.time_filter,
            skip_session_end=self.skip_session_end,
            min_signal_level=self.min_signal_level,
            isq_start_sec=self.isq_start_sec,
            isq_end_sec=self.isq_end_sec,
            entry_start_sec=self.entry_start_sec,
            entry_end_sec=self.entry_end_sec,
            entry_window_start=ENTRY_WINDOW_START,
            entry_window_end=ENTRY_WINDOW_END,
            intraday_exit_start=INTRADAY_EXIT_START,
            intraday_exit_end=INTRADAY_EXIT_END,
        )

        self.mode = mode
        self.api_key = api_key
        self.secret_key = secret_key
        raw_code = contract_code or getattr(_cfg, "CONTRACT_CODE", CONTRACT_CODE)
        if str(raw_code).upper().startswith("TXF"):
            raw_code = "MXFR1"
        self.contract_code = str(raw_code).strip().upper()
        self.point_value = resolve_point_value_for_contract(self.contract_code)
        self.slippage = float(getattr(_cfg, "SLIPPAGE_POINTS", SLIPPAGE_POINTS))
        self.commission = (
            float(commission)
            if commission is not None
            else float(resolve_commission_for_contract(self.contract_code))
        )
        self.tax_rate = float(getattr(_cfg, "FUTURES_TAX_RATE", FUTURES_TAX_RATE))

        self.detector = SMCDetector(
            swing_window_htf=pcfg["swing_window_htf"],
            swing_window_ltf=pcfg["swing_window_ltf"],
            htf_minutes=self.htf_minutes,
            ltf_minutes=self.ltf_minutes,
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
            cisd_time_filter=self.cisd_time_filter,
        )

        self._lock = threading.RLock()
        self._last_evaluated_ltf_ts: Optional[pd.Timestamp] = None
        self.active_position: Optional[Dict[str, Any]] = None
        self.pending_entry_order: Optional[Dict[str, Any]] = None
        self.mock_pending_order: Optional[Dict[str, Any]] = None
        self.last_tick_time: Optional[datetime.datetime] = None

        self.history_store = HistoryStore(
            contract_code=self.contract_code,
            preset=self.preset,
            mode=self.mode,
            htf_minutes=self.htf_minutes,
            ltf_minutes=self.ltf_minutes,
            rolling_cache_file=rolling_cache_file,
            lock=self._lock,
        )
        self.broker = ShioajiBroker(
            contract_code=self.contract_code,
            api_key=self.api_key,
            secret_key=self.secret_key,
            lock=self._lock,
        )
        if balance_file is not None:
            resolved_bal = balance_file
        else:
            mode_tag = "shioaji" if self.mode == "shioaji" else "mock"
            contract_tag = self.contract_code.lower()
            resolved_bal = os.path.abspath(
                os.path.join(
                    os.path.dirname(__file__),
                    "..",
                    "data",
                    f"balance_{mode_tag}_{self.preset}_{contract_tag}.json",
                )
            )
        self.ledger = BalanceLedger(resolved_bal, lock=self._lock)
        self.notifier = TradeNotifier()

        self._init_balance_file()
        if self.mode != "shioaji":
            self._init_history()

    # --- 相容性屬性轉發（讓測試與外部呼叫端維持既有介面） ---
    @property
    def history_1m(self) -> List[Dict[str, Any]]:
        return self.history_store.history_1m

    @history_1m.setter
    def history_1m(self, value: List[Dict[str, Any]]) -> None:
        self.history_store.history_1m = value

    @property
    def current_bar_1m(self) -> Optional[Dict[str, Any]]:
        return self.history_store.current_bar_1m

    @current_bar_1m.setter
    def current_bar_1m(self, value: Optional[Dict[str, Any]]) -> None:
        self.history_store.current_bar_1m = value

    @property
    def rolling_cache_file(self) -> Optional[str]:
        return self.history_store.rolling_cache_file

    @rolling_cache_file.setter
    def rolling_cache_file(self, value: Optional[str]) -> None:
        self.history_store.rolling_cache_file = value

    @property
    def api(self) -> Optional[Any]:
        return self.broker.api

    @api.setter
    def api(self, value: Optional[Any]) -> None:
        self.broker.api = value

    @property
    def contract(self) -> Optional[Any]:
        return self.broker.contract

    @contract.setter
    def contract(self, value: Optional[Any]) -> None:
        self.broker.contract = value

    @property
    def balance_file(self) -> str:
        return self.ledger.balance_file

    @balance_file.setter
    def balance_file(self, value: str) -> None:
        self.ledger.balance_file = value

    # --- 相容靜態／模組輔助介面 ---
    _normalize_action = staticmethod(normalize_action)
    _extract_order_id = staticmethod(extract_order_id)
    _extract_trade_id = staticmethod(extract_trade_id)
    _is_order_rejected_or_cancelled = staticmethod(is_order_rejected_or_cancelled)

    def _normalize_df_1m(self, df: pd.DataFrame) -> pd.DataFrame:
        return normalize_1m_timestamps(df)

    def _resolve_contract(self, api: Any, symbol: Optional[str] = None) -> Any:
        return self.broker.resolve_contract(api, symbol)

    def _get_rolling_cache_path(self) -> str:
        return self.history_store.get_rolling_cache_path()

    def _init_history(self):
        backfill = self._backfill_history_gap if self.api is not None else None
        self.history_store.init_history(backfill_fn=backfill)

    def _merge_bars_into_history(self, new_bars: List[Dict[str, Any]]) -> int:
        return self.history_store.merge_bars(new_bars)

    def _backfill_history_gap(self, max_backfill_days: int = 7):
        self.history_store.backfill_gap(
            self.api, self._resolve_contract, max_backfill_days=max_backfill_days
        )

    def _save_rolling_cache(self):
        self.history_store.save_rolling_cache()

    def _is_txf_trading_time(self, dt: Optional[datetime.datetime] = None) -> bool:
        return is_txf_trading_time(dt)

    @staticmethod
    def _is_off_hours(dt: datetime.datetime) -> bool:
        return is_off_hours(dt)

    def _safe_logout(self):
        self.broker.safe_logout()

    def _init_balance_file(self):
        self.ledger.init_balance_file()

    def _get_balance(self) -> float:
        return self.ledger.get_balance()

    def _update_balance(self, pnl: float):
        self.ledger.update_balance(pnl)

    def _reconcile_broker_positions(self) -> None:
        """開機與斷線重連時向 Shioaji 查詢真實未平倉部位並與本地狀態對帳。"""
        with self._lock:
            net_res = self.broker.query_net_position()
            if net_res is None:
                return
            broker_dir, broker_lots, broker_avg = net_res

            if broker_lots > 0 and self.active_position is None:
                _, max_dist = resolve_sl_bounds(
                    broker_avg,
                    sl_scale_mode=self.sl_scale_mode,
                    min_sl_points=self.min_sl_points,
                    max_sl_points=self.max_sl_points,
                    min_sl_pct=self.min_sl_pct,
                    max_sl_pct=self.max_sl_pct,
                )
                sl_dist = max_dist
                if broker_dir == "LONG":
                    sl_price = broker_avg - sl_dist
                    tp1_price = broker_avg + sl_dist * self.tp1_rr
                    tp2_price = broker_avg + sl_dist * self.default_rr
                else:
                    sl_price = broker_avg + sl_dist
                    tp1_price = broker_avg - sl_dist * self.tp1_rr
                    tp2_price = broker_avg - sl_dist * self.default_rr

                self.active_position = {
                    "direction": broker_dir,
                    "entry_price": broker_avg,
                    "real_entry_price": broker_avg,
                    "entry_filled_lots": broker_lots,
                    "entry_fill_value": broker_avg * broker_lots,
                    "entry_notice_sent": True,
                    "sl": sl_price,
                    "sl2": sl_price,
                    "sl1_hit": False,
                    "tp1": tp1_price,
                    "tp2": tp2_price,
                    "stage": 1,
                    "signal_level": 1,
                    "lots": broker_lots,
                    "addon_count": 0,
                    "reconciled": True,
                }
                self.pending_entry_order = None
                self.mock_pending_order = None
                tp_label = "TP" if self.tp_mode == "single" else "TP1"
                tp_disp = tp2_price if self.tp_mode == "single" else tp1_price
                warn_msg = (
                    f"🔄 [部位對帳恢復] 偵測到券商尚有 {broker_dir} {broker_lots} 口 @ {broker_avg:.1f}，"
                    f"已重建監控接管風控 (SL={sl_price:.1f}, {tp_label}={tp_disp:.1f})。"
                )
                logger.warning(warn_msg)
                self.notifier.send_settlement_alert(warn_msg)
            elif broker_lots == 0 and self.active_position is not None:
                logger.warning("⚠️ [部位對帳清理] 券商帳戶已無未平倉部位，清除本地殘留 active_position / pending_close。")
                self.active_position = None
            elif broker_lots > 0 and self.active_position is not None:
                pos = self.active_position
                if "pending_close" in pos:
                    logger.warning("⚠️ [部位對帳解鎖] 重連後清除未結算之 pending_close，並依券商口數校正。")
                    pos.pop("pending_close", None)
                pos["direction"] = broker_dir
                pos["lots"] = broker_lots
                pos["entry_filled_lots"] = broker_lots
                if broker_avg > 0:
                    pos["entry_fill_value"] = broker_avg * broker_lots
                    pos["real_entry_price"] = broker_avg
                if "remaining_lots" in pos:
                    pos["remaining_lots"] = broker_lots

    def _setup_shioaji_connection(self, is_reconnect: bool = False):
        with self._lock:
            if is_reconnect:
                logger.info(f"{C_CYAN}正在自動重新連線 Shioaji API...{C_RESET}")
            else:
                logger.info(f"{C_CYAN}正在登入 Shioaji API 進行實時監控...{C_RESET}")

            contract = self.broker.connect(
                is_reconnect=is_reconnect,
                on_order_callback=self._on_order_callback,
                on_tick_callback=self._process_new_tick,
                clear_current_bar_fn=lambda: setattr(self, "current_bar_1m", None),
            )
            logger.info(f"{C_GREEN}登入成功！已取得合約 ({contract.code})...{C_RESET}")
            self.last_tick_time = datetime.datetime.now()

            if not is_reconnect:
                self._init_history()
                self._reconcile_broker_positions()
                logger.info(
                    f"{C_GREEN}訂閱商品: {contract.code} - {contract.name} | Preset={self.preset} ({self.htf_minutes}M/{self.ltf_minutes}M){C_RESET}"
                )
                logger.info(f"{C_YELLOW}開始接收即時報價，按下 Ctrl+C 結束監控。{C_RESET}")
                logger.info("=" * 70)
                try:
                    self._analyze_and_print_state(trigger_actions=False)
                except Exception as e:
                    logger.warning(f"初始 SMC 運算提醒: {e}")
            else:
                logger.info("🔄 正在補拉斷線期間的歷史 K 線缺口...")
                try:
                    self._backfill_history_gap()
                except Exception as gap_err:
                    logger.warning(f"重連補拉缺口提醒: {gap_err}")
                self._reconcile_broker_positions()
                try:
                    self._analyze_and_print_state(trigger_actions=False)
                except Exception as e:
                    logger.warning(f"重連 SMC 運算提醒: {e}")
                logger.info(f"{C_GREEN}✅ Shioaji 重連完成！已恢復即時報價監聽。{C_RESET}")

    def _place_shioaji_order_with_retry(self, order, purpose: str = "委託"):
        return self.broker.place_order_with_retry(
            order,
            purpose=purpose,
            reconnect_fn=lambda: self._setup_shioaji_connection(is_reconnect=True),
        )

    def run(self):
        try:
            if self.mode == "shioaji":
                try:
                    self._run_shioaji()
                except KeyboardInterrupt:
                    logger.info("監控已手動終止。")
                    return
                except Exception as e:
                    logger.error(f"❌ Shioaji 實盤監控異常終止（禁止退回 mock）: {e}")
                    raise
            elif self.mode == "mock":
                try:
                    self._run_mock()
                except KeyboardInterrupt:
                    logger.info("模擬監控已手動終止。")
                    return
        finally:
            self._flush_current_bar_on_session_close(datetime.datetime.now(), allow_isq=False)
            self._save_rolling_cache()
            self._safe_logout()
            self.notifier.flush(timeout=2.0)

    def _run_isq_cleanup(self, ref_dt: datetime.datetime) -> None:
        with self._lock:
            if self.pending_entry_order is not None:
                self._cancel_pending_entry_order("⏰ 當沖強平時段撤銷未成交掛單")
            pos = self.active_position
            if pos is not None and "pending_close" not in pos:
                close_lots = pos.get("remaining_lots", pos.get("lots", 0))
                if close_lots > 0:
                    self._send_close_order(
                        close_lots,
                        "FINAL",
                        f"⏰ 當沖強制平倉 ({INTRADAY_EXIT_START}-{INTRADAY_EXIT_END})",
                    )

    def _flush_current_bar_on_session_close(
        self, now: Optional[datetime.datetime] = None, allow_isq: bool = True
    ) -> None:
        if now is None:
            now = datetime.datetime.now()
        flushed = False
        with self._lock:
            if self.current_bar_1m is not None:
                bar = dict(self.current_bar_1m)
                self.current_bar_1m = None
                self._merge_bars_into_history([bar])
                flushed = True
                logger.info(f"📥 [休市強制收線] 已將未收盤 K 棒 ({bar['ts']}) 歸檔至 history_1m。")
            if allow_isq and self.isq_mode:
                t = now.time()
                if datetime.time(13, 45) <= t < datetime.time(15, 0):
                    self._run_isq_cleanup(now)
        if flushed:
            self._save_rolling_cache()

    def _on_session_transition(
        self, now: datetime.datetime, was_trading: bool, is_trading: bool
    ) -> None:
        """休市轉開盤瞬間（如 08:45 / 15:00）重設 last_tick_time，避免將盤間休市計入斷線看門狗。"""
        if not was_trading and is_trading:
            with self._lock:
                self.last_tick_time = now

    def _run_shioaji(self):
        self._setup_shioaji_connection(is_reconnect=False)
        RECONNECT_TIMEOUT_SECONDS = 90
        MARKET_CLOSED_LOG_INTERVAL = 300
        last_closed_notice_time = 0.0
        reconnect_cooldown_until = 0.0
        consecutive_reconnect_failures = 0
        was_trading = self._is_txf_trading_time(datetime.datetime.now())

        while True:
            time.sleep(1)
            now = datetime.datetime.now()
            is_trading = self._is_txf_trading_time(now)

            if was_trading and not is_trading:
                self._flush_current_bar_on_session_close(now, allow_isq=True)
            self._on_session_transition(now, was_trading, is_trading)
            was_trading = is_trading

            with self._lock:
                last_tick = self.last_tick_time
            idle = (now - last_tick).total_seconds() if last_tick is not None else 0.0

            if is_trading:
                if idle >= RECONNECT_TIMEOUT_SECONDS:
                    current_ts = time.time()
                    if current_ts >= reconnect_cooldown_until:
                        logger.warning(
                            f"⚠️ [連線中斷警報] 交易時段已 {int(idle)} 秒未收到報價，啟動自動重連與對帳..."
                        )
                        try:
                            self._setup_shioaji_connection(is_reconnect=True)
                            consecutive_reconnect_failures = 0
                            reconnect_cooldown_until = current_ts + 30.0
                        except Exception as rec_err:
                            consecutive_reconnect_failures += 1
                            wait_sec = min(30 * consecutive_reconnect_failures, 180)
                            reconnect_cooldown_until = current_ts + wait_sec
                            logger.error(
                                f"❌ 自動重連失敗 (連續第 {consecutive_reconnect_failures} 次): {rec_err}，{wait_sec} 秒後重試..."
                            )
            else:
                current_ts = time.time()
                if current_ts - last_closed_notice_time >= MARKET_CLOSED_LOG_INTERVAL:
                    logger.info("🌙 [非交易時段待機中] 台指期目前休市或盤後維護中，等待開盤...")
                    last_closed_notice_time = current_ts

    def _handle_order_status_event(self, msg: Dict[str, Any]) -> None:
        if not self.broker.is_msg_for_this_contract(msg):
            return
        rejected, err_detail = is_order_rejected_or_cancelled(msg)
        if not rejected:
            return

        ord_id = extract_order_id(msg)
        ord_part = msg.get("order") if isinstance(msg.get("order"), dict) else {}
        action = normalize_action(ord_part.get("action") or msg.get("action"))

        pending = self.pending_entry_order
        if pending is not None:
            pending_action = "Buy" if pending["direction"] == "LONG" else "Sell"
            pending_id = pending.get("ordno")
            if (ord_id and pending_id and ord_id == pending_id) or (
                action == pending_action and self.active_position is None
            ):
                self.pending_entry_order = None
                self.mock_pending_order = None
                logger.warning(f"⚠️ [委託取消/拒單] 未成交限價進場單已解除 ({err_detail})")
                return

        pos = self.active_position
        if not pos:
            return

        entry_action = "Buy" if pos["direction"] == "LONG" else "Sell"
        close_action = "Sell" if pos["direction"] == "LONG" else "Buy"

        cancelled_addons = pos.get("_cancelled_addon_ordnos")
        if ord_id and isinstance(cancelled_addons, set) and ord_id in cancelled_addons:
            cancelled_addons.discard(ord_id)
            logger.info(f"ℹ️ [已撤加碼單回報確認] 委託 {ord_id} 已取消 ({err_detail})")
            return

        if "pending_close" in pos:
            close_info = pos["pending_close"]
            close_id = close_info.get("ordno")
            if (ord_id and close_id and ord_id == close_id) or (action == close_action) or (action is None):
                pos.pop("pending_close", None)
                if close_info.get("stage_type") == "SL1":
                    pos["sl1_hit"] = False
                if close_info.get("stage_type") == "REVERSE":
                    pos.pop("pending_reverse_order", None)
                logger.error(f"❌ [平倉委託拒單/取消] 已解除 pending_close 死鎖 ({err_detail})")
                self.notifier.send_settlement_alert(
                    f"🚨 <b>[平倉委託拒單/取消]</b> 已自動解除鎖定將重試\n原因：<code>{err_detail}</code>"
                )
                return

        if pos.get("pending_addon") is not None:
            addon_info = pos["pending_addon"]
            addon_id = addon_info.get("ordno")
            if (ord_id and addon_id and ord_id == addon_id) or (action == entry_action) or (action is None):
                snap = pos.pop("_pre_addon_snapshot", None)
                pos.pop("pending_addon", None)
                if isinstance(snap, dict):
                    for k, v in snap.items():
                        if v is None and k == "remaining_lots":
                            pos.pop("remaining_lots", None)
                        else:
                            pos[k] = v
                logger.warning(f"⚠️ [加碼委託拒單/取消] 已回滾部位至加碼前狀態 ({err_detail})")
                return

        if action == entry_action or action is None:
            filled = int(pos.get("entry_filled_lots", 0) or 0)
            if filled <= 0:
                self.active_position = None
                logger.error(f"❌ [初倉委託拒單/取消] 0 口成交，已清除本地幽靈部位 ({err_detail})")
                self.notifier.send_settlement_alert(
                    f"🚨 <b>[初倉委託拒單/取消]</b> 已清除本地未成交部位\n原因：<code>{err_detail}</code>"
                )
            elif filled < pos.get("lots", filled):
                pos["lots"] = filled
                if "remaining_lots" in pos:
                    pos["remaining_lots"] = filled
                logger.warning(f"⚠️ [初倉部分成交後取消] 部位口數已鎖定為實得 {filled} 口 ({err_detail})")

    def _activate_pending_entry_on_deal(self, fill_price: float, fill_qty: int, ord_id: Optional[str]) -> bool:
        pending = self.pending_entry_order
        if pending is None:
            return False

        self.pending_entry_order = None
        self.mock_pending_order = None

        target_lots = int(pending.get("lots", self.order_lots))
        pos = dict(pending)
        pos.pop("bars_pending", None)
        pos["target_lots"] = target_lots
        pos["lots"] = fill_qty
        pos["entry_filled_lots"] = fill_qty
        pos["entry_fill_value"] = fill_price * fill_qty
        pos["real_entry_price"] = fill_price
        if pending.get("trade") is not None:
            pos["entry_trade"] = pending["trade"]
        if ord_id:
            pos["entry_ordno"] = ord_id

        if self.entry_mode == "limit":
            if not (self.sl_mode == "two_stage" and pending.get("sl2") is not None and not pd.isna(pending["sl2"])):
                pos["sl2"] = pos["sl"]
            pos["entry_price"] = fill_price

        self.active_position = pos
        return True

    def _on_order_callback(self, stat: Any, msg: dict):
        try:
            with self._lock:
                os_cls = getattr(sj, "OrderState", None) or getattr(sc, "OrderState", None)
                futures_order = getattr(os_cls, "FuturesOrder", None)
                if stat == futures_order or getattr(stat, "name", "") == "FuturesOrder":
                    self._handle_order_status_event(msg)
                    return

                futures_deal = getattr(os_cls, "FuturesDeal", None)
                if stat == futures_deal or getattr(stat, "name", "") == "FuturesDeal":
                    if not self.broker.is_msg_for_this_contract(msg):
                        return
                    action = normalize_action(msg.get("action"))
                    price = float(msg.get("price"))
                    fill_qty = int(msg.get("quantity"))
                    ord_id = extract_order_id(msg)
                    print()
                    logger.info(f"⚡ [成交回報] Action: {action or msg.get('action')}, 價格: {price}, 口數: {fill_qty}")

                    if fill_qty <= 0:
                        return

                    if self.active_position is None and self.pending_entry_order is not None:
                        pending_action = "Buy" if self.pending_entry_order["direction"] == "LONG" else "Sell"
                        if action is None or action == pending_action:
                            self._activate_pending_entry_on_deal(price, fill_qty, ord_id)
                            self._send_open_report_if_needed(self.active_position, price)
                            return

                    pos = self.active_position
                    if not pos:
                        logger.warning(f"⚠️ 收到無對應持倉之成交回報，已略過: Action={action}, 價格={price}, 口數={fill_qty}")
                        return

                    entry_action = "Buy" if pos["direction"] == "LONG" else "Sell"
                    close_action = "Sell" if pos["direction"] == "LONG" else "Buy"

                    if action == entry_action or (action is None and "pending_close" not in pos):
                        pos["entry_filled_lots"] = pos.get("entry_filled_lots", 0) + fill_qty
                        pos["entry_fill_value"] = pos.get("entry_fill_value", 0.0) + price * fill_qty
                        pos["real_entry_price"] = pos["entry_fill_value"] / pos["entry_filled_lots"]

                        if pos.get("pending_addon") is not None:
                            addon_info = pos["pending_addon"]
                            addon_info["filled_lots"] = addon_info.get("filled_lots", 0) + fill_qty
                            prev_base = int(addon_info.get("base_lots", pos.get("remaining_lots", pos.get("lots", 0))))
                            pos["lots"] = prev_base + addon_info["filled_lots"]
                            if "remaining_lots" in pos:
                                pos["remaining_lots"] = pos["lots"]
                            if addon_info["filled_lots"] >= addon_info["req_lots"]:
                                pos["addon_count"] = pos.get("addon_count", 0) + 1
                                pos.pop("pending_addon", None)
                                pos.pop("_pre_addon_snapshot", None)
                                pos.pop("remaining_lots", None)
                        elif pos.get("target_lots") and pos["entry_filled_lots"] > pos.get("lots", 0):
                            pos["lots"] = min(pos["entry_filled_lots"], pos["target_lots"])

                        self._send_open_report_if_needed(pos, price)
                        return

                    if action == close_action or (action is None and "pending_close" in pos):
                        if "pending_close" not in pos:
                            logger.warning(
                                f"⚠️ 收到平倉方向成交但本地無 pending_close (Action={action}, qty={fill_qty}, price={price})，已略過。"
                            )
                            return
                        close_info = pos["pending_close"]
                        close_info["filled_lots"] = close_info.get("filled_lots", 0) + fill_qty
                        close_info["total_value"] = close_info.get("total_value", 0.0) + price * fill_qty

                        if close_info["filled_lots"] >= close_info["req_lots"]:
                            avg_exit = close_info["total_value"] / close_info["filled_lots"]
                            pos.pop("pending_close", None)
                            self._process_settlement_deal(avg_exit, close_info)
        except Exception as e:
            logger.error(f"處理成交/委託回報失敗: {e}")

    def _send_open_report_if_needed(self, pos: Optional[Dict[str, Any]], fill_price: float) -> None:
        if pos is None or pos.get("entry_notice_sent", False):
            return
        pos["entry_notice_sent"] = True
        contract_label = getattr(self.contract, "code", None) or self.contract_code
        lots = pos.get("target_lots", pos.get("lots", self.order_lots))
        self.notifier.send_open_report(
            contract_label=contract_label,
            preset=self.preset,
            direction=pos.get("direction", "UNKNOWN"),
            fill_price=fill_price,
            sl=pos.get("sl", 0),
            tp1=pos.get("tp1", 0),
            tp2=pos.get("tp2", pos.get("tp1", 0)),
            tp_mode=self.tp_mode,
            lots=lots,
        )

    def _latest_price(self) -> Optional[float]:
        return self.history_store.latest_price()

    def _process_settlement_deal(self, exit_price: float, close_info: dict):
        pos = self.active_position
        if not pos:
            return

        entry_p = pos.get("real_entry_price", pos["entry_price"])
        req_lots = close_info["req_lots"]
        stage_type = close_info["stage_type"]
        reason = close_info["reason"]
        contract_label = getattr(self.contract, "code", None) or self.contract_code

        net_pts, net_pnl = self._calc_pnl(entry_p, exit_price, pos["direction"], req_lots)
        self._update_balance(net_pnl)
        balance_str = f"{self._get_balance():+,.0f} NTD"

        if stage_type in ("SL", "SL1"):
            self.notifier.send_sl_report(
                stage_type=stage_type,
                contract_label=contract_label,
                preset=self.preset,
                direction=pos["direction"],
                reason=reason,
                entry_p=entry_p,
                exit_price=exit_price,
                req_lots=req_lots,
                net_pnl=net_pnl,
                net_pts=net_pts,
                balance_str=balance_str,
            )
            if stage_type == "SL1":
                pos["pnl_stage1"] = pos.get("pnl_stage1", 0.0) + net_pnl
                self._remove_closed_entry_basis(pos, entry_p, req_lots)
                if self.mode == "shioaji":
                    remaining = int(pos.get("entry_filled_lots", 0) or 0)
                else:
                    remaining = max(0, int(pos.get("remaining_lots", pos.get("lots", self.order_lots))) - req_lots)
                pos["remaining_lots"] = remaining
                if remaining <= 0:
                    self._finish_or_dispatch_next(pos)
            else:
                self._finish_or_dispatch_next(pos)

        elif stage_type == "TP1":
            pos["pnl_stage1"] = pos.get("pnl_stage1", 0.0) + net_pnl
            self._remove_closed_entry_basis(pos, entry_p, req_lots)
            if self.mode == "shioaji":
                remaining = int(pos.get("entry_filled_lots", 0) or 0)
            else:
                remaining = max(0, int(pos.get("remaining_lots", pos.get("lots", self.order_lots))) - req_lots)
            pos["remaining_lots"] = remaining
            if remaining > 0:
                pos["stage"] = 2
                pos["sl"] = pos.get("real_entry_price", pos["entry_price"])
                pos["sl2"] = pos["sl"]
                status_line = f"🛡️ <b>風控狀態</b>：剩餘 {remaining} 口停損已移至保本\n"
            else:
                status_line = "🛡️ <b>風控狀態</b>：實有部位已全數平倉結算\n"

            self.notifier.send_tp1_report(
                contract_label=contract_label,
                preset=self.preset,
                direction=pos["direction"],
                reason=reason,
                entry_p=entry_p,
                exit_price=exit_price,
                req_lots=req_lots,
                net_pnl=net_pnl,
                status_line=status_line,
                balance_str=balance_str,
            )
            if remaining <= 0:
                self._finish_or_dispatch_next(pos)

        elif stage_type in ("FINAL", "REVERSE"):
            tot_pnl = pos.get("pnl_stage1", 0.0) + net_pnl
            self.notifier.send_final_report(
                contract_label=contract_label,
                preset=self.preset,
                direction=pos["direction"],
                reason=reason,
                entry_p=entry_p,
                exit_price=exit_price,
                req_lots=req_lots,
                net_pnl=net_pnl,
                tot_pnl=tot_pnl,
                balance_str=balance_str,
            )
            if stage_type == "REVERSE" and "pending_reverse_order" in pos:
                rev = pos.pop("pending_reverse_order")
                pos.pop("pending_new_order", None)
                self.active_position = None
                self._dispatch_queued_order(
                    rev, "反手開倉", default_lots=self.order_lots, default_level=self.min_signal_level
                )
            elif stage_type == "FINAL" and "pending_new_order" in pos:
                new_ord = pos.pop("pending_new_order")
                self.active_position = None
                self._dispatch_queued_order(new_ord, "接力開倉")
            else:
                self.active_position = None

    def _finish_or_dispatch_next(self, pos: Dict[str, Any]) -> None:
        if "pending_new_order" in pos:
            new_ord = pos.pop("pending_new_order")
            self.active_position = None
            self._dispatch_queued_order(new_ord, "接力開倉")
        else:
            self.active_position = None

    def _dispatch_queued_order(
        self, ord_info: Dict[str, Any], label: str, default_lots: Optional[int] = None, default_level: int = 1
    ) -> None:
        gap_limit = float(getattr(_cfg, "MAX_GAP_FILTER_POINTS", MAX_GAP_FILTER_POINTS))
        latest_p = self._latest_price()
        if latest_p is not None and abs(latest_p - ord_info["entry_price"]) > gap_limit:
            skip_msg = (
                f"⏸️ [{label}跳空取消] 最新價 {latest_p:.1f} 距離進場價 {ord_info['entry_price']:.1f} "
                f"超過 {gap_limit:.0f} 點，放棄本次{label}。"
            )
            logger.warning(skip_msg)
            self.notifier.send_settlement_alert(skip_msg)
            return

        eff_default_lots = default_lots if default_lots is not None else self.order_lots
        lots = int(ord_info.get("lots", eff_default_lots))
        sig_lvl = int(ord_info.get("signal_level", default_level))
        logger.info(f"🚀 [{label}] 平倉結算完成，送出 {ord_info['direction']} {lots} 口新倉")
        self._place_simulated_2stage_order(
            ord_info["direction"],
            ord_info["entry_price"],
            ord_info["sl_price"],
            ord_info["tp1_price"],
            signal_level=sig_lvl,
            lots=lots,
            sl2_price=ord_info.get("sl2_price"),
            tp2_price=ord_info.get("tp2_price"),
            current_price=latest_p,
        )

    def _run_mock(self):
        logger.info(
            f"{C_CYAN}啟動模擬實時監控 [{self.preset}] ({self.htf_minutes}M/{self.ltf_minutes}M, 1M 加速為每 10 秒一根)...{C_RESET}"
        )
        logger.info(f"{C_YELLOW}開始接收模擬報價，按下 Ctrl+C 結束監控。{C_RESET}")
        logger.info("=" * 70)

        with self._lock:
            last_price = self.history_1m[-1]["close"] if self.history_1m else 23000.0

        while True:
            dt = datetime.datetime.now()
            tick_change = np.random.normal(0, 2.5)
            price = round(last_price + tick_change, 1)
            vol = int(np.random.randint(10, 50))
            self._process_new_tick(price, vol, dt)
            last_price = price
            time.sleep(2)

    def _ltf_bucket(self, dt: datetime.datetime, time_step: int) -> pd.Timestamp:
        ts = pd.Timestamp(dt)
        if time_step == 60:
            return ts.floor(f"{self.ltf_minutes}min")
        return ts.floor(f"{self.ltf_minutes * time_step}s")

    def _advance_pending_order_1m(self, bar_dt: datetime.datetime) -> None:
        if self.pending_entry_order is None:
            return
        self.pending_entry_order["bars_pending"] = self.pending_entry_order.get("bars_pending", 0) + 1
        bar_sec = bar_dt.hour * 3600 + bar_dt.minute * 60 + bar_dt.second
        if self.isq_mode and (self.isq_start_sec <= bar_sec <= self.isq_end_sec):
            self._cancel_pending_entry_order("進入當沖強平時段")
        elif self.pending_entry_order["bars_pending"] > self.max_pending_bars:
            self._cancel_pending_entry_order(f"超過 {self.max_pending_bars} 根 1M K 棒未成交")

    def _process_new_tick(self, price: float, vol: int, dt: Any):
        """合建 1M K 線，逐 Tick 檢查停損停利，並僅在 LTF (如 5M) K 棒完整收線時觸發 SMC 結構訊號分析。"""
        if isinstance(dt, str):
            dt = pd.to_datetime(dt).to_pydatetime()
        elif hasattr(dt, "to_pydatetime"):
            dt = dt.to_pydatetime()
        elif not isinstance(dt, datetime.datetime):
            dt = datetime.datetime.now()

        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)

        with self._lock:
            self.last_tick_time = datetime.datetime.now()

            if self._is_off_hours(dt):
                if self.current_bar_1m is not None:
                    self._flush_current_bar_on_session_close(dt, allow_isq=True)
                return

            time_step = 10 if self.mode == "mock" else 60
            bar_ts = dt.replace(second=0, microsecond=0) if time_step == 60 else dt

            if self.current_bar_1m is not None and bar_ts < self.current_bar_1m["ts"]:
                logger.warning(
                    f"⚠️ 收到時間倒退的 tick（{dt.strftime('%H:%M:%S.%f')} 早於目前 K 線 "
                    f"{self.current_bar_1m['ts'].strftime('%H:%M:%S.%f')}），已略過。"
                )
                return

            if self.current_bar_1m is None:
                self.current_bar_1m = {
                    "ts": bar_ts,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": vol,
                }
                logger.info(f"⚡ [開始新 1M K 線] {bar_ts.strftime('%H:%M:%S')} | 成交價: {C_BOLD}{price}{C_RESET} | 量: {vol}")
                self._match_mock_pending_entry(price)
                if self.tick_exit_enabled:
                    self._check_tick_settlement(price, dt)
            else:
                cb = self.current_bar_1m
                if time_step == 60:
                    is_new_bar = bar_ts != cb["ts"]
                else:
                    time_diff = (dt - cb["ts"]).total_seconds()
                    is_new_bar = (dt.minute != cb["ts"].minute) or (time_diff >= time_step)

                if not is_new_bar:
                    cb["high"] = max(cb["high"], price)
                    cb["low"] = min(cb["low"], price)
                    cb["close"] = price
                    cb["volume"] += vol
                    ts_str = dt.strftime("%H:%M:%S")
                    print(
                        f"\r⚡ [即時報價] {ts_str} | 現價: {price:.1f} | 單量: {vol} | 1M (高:{cb['high']:.1f} 低:{cb['low']:.1f})",
                        end="",
                        flush=True,
                    )
                    self._match_mock_pending_entry(price)
                    if self.tick_exit_enabled:
                        self._check_tick_settlement(price, dt)
                else:
                    print("\n")
                    self._merge_bars_into_history([cb])
                    self.current_bar_1m = {
                        "ts": bar_ts,
                        "open": price,
                        "high": price,
                        "low": price,
                        "close": price,
                        "volume": vol,
                    }
                    self._advance_pending_order_1m(cb["ts"])
                    self._evaluate_price_exits(
                        high=float(cb["high"]),
                        low=float(cb["low"]),
                        ref_dt=cb["ts"],
                        is_tick=False,
                    )

                    prev_ltf_bucket = self._ltf_bucket(cb["ts"], time_step)
                    curr_ltf_bucket = self._ltf_bucket(bar_ts, time_step)
                    if curr_ltf_bucket > prev_ltf_bucket:
                        self._analyze_and_print_state(
                            trigger_actions=True,
                            advance_pending_1m=False,
                            entry_exec_price=price,
                        )

                    self._match_mock_pending_entry(price)
                    if self.tick_exit_enabled:
                        self._check_tick_settlement(price, dt)

    def _match_mock_pending_entry(self, price: float) -> None:
        if self.mode == "mock" and self.pending_entry_order is not None:
            o = self.pending_entry_order
            if (o["direction"] == "LONG" and price <= o["entry_price"]) or (
                o["direction"] == "SHORT" and price >= o["entry_price"]
            ):
                fill_p = float(o["entry_price"])
                self._activate_pending_entry_on_deal(fill_p, int(o["lots"]), None)
                pos = self.active_position
                if pos is not None:
                    self._send_open_report_if_needed(pos, fill_p)
                logger.info(f"✅ [Mock Limit] 限價單已觸發成交: {o['direction']} @ {fill_p}")

    def _cancel_pending_entry_order(self, reason: str) -> None:
        pending = self.pending_entry_order
        if pending is None:
            return
        if self.mode == "shioaji" and self.api is not None and pending.get("trade") is not None:
            try:
                self.broker.cancel_order(pending["trade"])
            except Exception as e:
                logger.warning(f"撤銷限價單失敗 ({reason}): {e}")
        logger.info(f"🗑️ [撤銷限價單] {pending['direction']} @ {pending['entry_price']:.1f} | 原因: {reason}")
        self.pending_entry_order = None
        self.mock_pending_order = None

    def _analyze_and_print_state(
        self,
        trigger_actions: bool = True,
        advance_pending_1m: bool = True,
        entry_exec_price: Optional[float] = None,
    ):
        """合成已收盤 HTF 與 LTF K 線，透過 engine.py 執行無未來函數 SMC 偵測並對齊 Backtester 下單與風控。"""
        with self._lock:
            if not self.history_1m:
                return
            df_1m = pd.DataFrame(self.history_1m)
            df_ltf = resample_timeframe(df_1m, minutes=self.ltf_minutes, include_last_1m_ts=True)
            if df_ltf.empty:
                return

            is_mock = self.detector._is_mock_accelerated(df_ltf["ts"])
            ltf_close_ts = compute_bar_close_ts(df_ltf["ts"], self.ltf_minutes, is_mock=is_mock)
            cur_decision_ts = pd.Timestamp(ltf_close_ts.iloc[-1])

            df_htf = resample_timeframe(df_1m, minutes=self.htf_minutes, include_last_1m_ts=True)
            if not df_htf.empty:
                htf_close_ts = compute_bar_close_ts(df_htf["ts"], self.htf_minutes, is_mock=is_mock)
                df_htf = df_htf[htf_close_ts <= cur_decision_ts].reset_index(drop=True)

            df_htf_proc = self.detector.process_htf_structure(df_htf, htf_minutes=self.htf_minutes)
            df_ltf_proc = self.detector.process_ltf_signals(
                df_ltf,
                df_htf_proc,
                htf_minutes=self.htf_minutes,
                ltf_minutes=self.ltf_minutes,
            )
            if df_ltf_proc.empty:
                return

            last_bar = df_ltf_proc.iloc[-1]
            ltf_ts = pd.Timestamp(last_bar["ts"])
            last_1m_ts = pd.Timestamp(last_bar.get("last_1m_ts", last_bar["ts"]))

            if trigger_actions and advance_pending_1m:
                self._advance_pending_order_1m(last_1m_ts.to_pydatetime())

            if trigger_actions and self._last_evaluated_ltf_ts is not None and ltf_ts <= self._last_evaluated_ltf_ts:
                return
            if trigger_actions:
                self._last_evaluated_ltf_ts = ltf_ts

            ts_str = last_1m_ts.strftime("%H:%M:%S")
            ref_close = float(last_bar["close"])
            exec_price = float(entry_exec_price) if entry_exec_price is not None else ref_close
            trend_htf = str(last_bar["trend_5m"])

            bar_time = last_1m_ts.time()
            bar_sec = bar_time.hour * 3600 + bar_time.minute * 60 + bar_time.second

            if trigger_actions:
                self._check_position_settlement(last_bar)

            cisd_bull = bool(last_bar["cisd_bullish"])
            cisd_bear = bool(last_bar["cisd_bearish"])
            mss_bull = bool(last_bar["mss_bullish"])
            mss_bear = bool(last_bar["mss_bearish"])
            sweep_low_f = bool(last_bar["sweep_low"])
            sweep_high_f = bool(last_bar["sweep_high"])

            disp_dir, _, disp_key = display_signal(
                cisd_bull, cisd_bear, mss_bull, mss_bear, sweep_low_f, sweep_high_f
            )
            disp_styles = {
                "CISD_BULL": (
                    f"{C_GREEN}{C_BOLD}★★★ [價格交付改變] {self.ltf_minutes}M CISD Bullish 爆量突破對立 OB！{C_RESET}",
                    f"★★★ [{self.ltf_minutes}M CISD Bullish] 爆量突破 (多頭訊號)！",
                ),
                "CISD_BEAR": (
                    f"{C_RED}{C_BOLD}★★★ [價格交付改變] {self.ltf_minutes}M CISD Bearish 爆量跌破對立 OB！{C_RESET}",
                    f"★★★ [{self.ltf_minutes}M CISD Bearish] 爆量跌破 (空頭訊號)！",
                ),
                "MSS_BULL": (
                    f"{C_GREEN}{C_BOLD}★★ [結構轉換] {self.ltf_minutes}M MSS Bullish 確立！{C_RESET}",
                    f"★★ [{self.ltf_minutes}M MSS Bullish] 結構轉多！",
                ),
                "MSS_BEAR": (
                    f"{C_RED}{C_BOLD}★★ [結構轉換] {self.ltf_minutes}M MSS Bearish 確立！{C_RESET}",
                    f"★★ [{self.ltf_minutes}M MSS Bearish] 結構轉空！",
                ),
                "SWEEP_LOW": (
                    f"{C_GREEN}{C_BOLD}★ [流動性掠奪] {self.ltf_minutes}M Sweep Low 形成！(買方防守){C_RESET}",
                    f"★ [{self.ltf_minutes}M Sweep Low] 買方防守 (多頭訊號)！",
                ),
                "SWEEP_HIGH": (
                    f"{C_RED}{C_BOLD}★ [流動性掠奪] {self.ltf_minutes}M Sweep High 形成！(賣方防守){C_RESET}",
                    f"★ [{self.ltf_minutes}M Sweep High] 賣方防守 (空頭訊號)！",
                ),
            }
            if disp_key is not None:
                signal_str, _ = disp_styles[disp_key]
                has_any_signal = True
            else:
                signal_str = f"{C_BOLD}無特殊信號{C_RESET}"
                has_any_signal = False

            bull_ob = (
                f"[{last_bar['bullish_ob_low']:.1f} - {last_bar['bullish_ob_high']:.1f}]"
                if not np.isnan(last_bar["bullish_ob_low"])
                else "無"
            )
            bear_ob = (
                f"[{last_bar['bearish_ob_low']:.1f} - {last_bar['bearish_ob_high']:.1f}]"
                if not np.isnan(last_bar["bearish_ob_low"])
                else "無"
            )

            trend_color = C_GREEN if trend_htf == "BULLISH" else (C_RED if trend_htf == "BEARISH" else C_RESET)
            logger.info(
                f"[{ts_str}] {self.ltf_minutes}M 收盤: {C_BOLD}{ref_close}{C_RESET} | "
                f"大結構 ({self.htf_minutes}M): {trend_color}{C_BOLD}{trend_htf}{C_RESET} | Preset: {self.preset}"
            )
            logger.info(f"       即時信號 : {signal_str}")
            logger.info(f"       多頭 OB  : {C_GREEN}{bull_ob}{C_RESET} | 空頭 OB  : {C_RED}{bear_ob}{C_RESET}")
            logger.info("-" * 70)

            signal_direction, signal_level = aligned_entry_signal(
                trend_htf, cisd_bull, cisd_bear, mss_bull, mss_bear, sweep_low_f, sweep_high_f
            )
            has_signal = signal_direction is not None

            if (has_any_signal or has_signal) and not trigger_actions:
                logger.info("       （初始結構運算偵測到訊號條件，使用歷史快取故略過下單）")
                return

            if not trigger_actions:
                return

            if not has_signal:
                if has_any_signal and disp_dir is not None:
                    logger.info(
                        f"       🚫 [訊號過濾] {self.htf_minutes}M 大趨勢未對齊 (trend={trend_htf})，{disp_dir} 訊號略過"
                    )
                return

            aligned_key_map = {
                ("LONG", 3): "CISD_BULL",
                ("LONG", 2): "MSS_BULL",
                ("LONG", 1): "SWEEP_LOW",
                ("SHORT", 3): "CISD_BEAR",
                ("SHORT", 2): "MSS_BEAR",
                ("SHORT", 1): "SWEEP_HIGH",
            }
            signal_tg_name = disp_styles[aligned_key_map[(signal_direction, signal_level)]][1]

            if self.pending_entry_order is not None and self.pending_entry_order["direction"] != signal_direction:
                self._cancel_pending_entry_order(f"出現反向 {self.htf_minutes}M 對齊訊號")

            block_reason = entry_block_reason(
                self.rule_cfg,
                bar_sec,
                is_session_closing_bar(last_1m_ts, self.ltf_minutes),
                bool(last_bar.get("is_volatile", True)),
                signal_level,
            )
            can_open_new = block_reason is None

            pos = self.active_position
            if not can_open_new:
                if (
                    pos is not None
                    and pos["direction"] != signal_direction
                    and "pending_close" not in pos
                ):
                    close_lots = int(pos.get("remaining_lots", pos.get("lots", self.order_lots)))
                    if close_lots > 0:
                        self._send_close_order(
                            close_lots,
                            "FINAL",
                            f"🔄 反向 {self.htf_minutes}M 對齊訊號平倉（因 {block_reason} 不反手開新倉）",
                        )
                logger.info(f"       🚫 [訊號過濾] {block_reason}，略過新開倉/加碼")
                return

            dt_str = last_1m_ts.strftime("%Y-%m-%d %H:%M:%S")
            is_bullish_signal = signal_direction == "LONG"
            if is_bullish_signal:
                ob_low = last_bar["bullish_ob_low"]
                ob_high = last_bar["bullish_ob_high"]
                entry_price = (
                    float(ob_high) if (self.entry_mode == "limit" and not np.isnan(ob_high)) else exec_price
                )
                levels = compute_sl_tp_levels(
                    direction="LONG",
                    entry_price=entry_price,
                    ref_close=ref_close,
                    ob_low=ob_low,
                    ob_high=ob_high,
                    confirmed_sl=last_bar.get("confirmed_sl_1m", np.nan),
                    confirmed_sh=np.nan,
                    leg_low=last_bar.get("leg_low_1m", np.nan),
                    leg_high=np.nan,
                    sl_mode=self.sl_mode,
                    tp1_rr=self.tp1_rr,
                    default_rr=self.default_rr,
                    sl_scale_mode=self.sl_scale_mode,
                    min_sl_points=self.min_sl_points,
                    max_sl_points=self.max_sl_points,
                    min_sl_pct=self.min_sl_pct,
                    max_sl_pct=self.max_sl_pct,
                )
            else:
                ob_high = last_bar["bearish_ob_high"]
                ob_low = last_bar["bearish_ob_low"]
                entry_price = (
                    float(ob_low) if (self.entry_mode == "limit" and not np.isnan(ob_low)) else exec_price
                )
                levels = compute_sl_tp_levels(
                    direction="SHORT",
                    entry_price=entry_price,
                    ref_close=ref_close,
                    ob_low=ob_low,
                    ob_high=ob_high,
                    confirmed_sl=np.nan,
                    confirmed_sh=last_bar.get("confirmed_sh_1m", np.nan),
                    leg_low=np.nan,
                    leg_high=last_bar.get("leg_high_1m", np.nan),
                    sl_mode=self.sl_mode,
                    tp1_rr=self.tp1_rr,
                    default_rr=self.default_rr,
                    sl_scale_mode=self.sl_scale_mode,
                    min_sl_points=self.min_sl_points,
                    max_sl_points=self.max_sl_points,
                    min_sl_pct=self.min_sl_pct,
                    max_sl_pct=self.max_sl_pct,
                )

            logger.signal(f"訊號觸發，發送 Telegram 通知: {signal_tg_name}")
            self._handle_signal_action(
                signal_direction,
                signal_level,
                signal_tg_name,
                entry_price,
                levels["sl1"],
                levels["tp1"],
                exec_price,
                dt_str,
                trend_htf,
                sl2_price=levels["sl2"],
                tp2_price=levels["tp2"],
            )

    def _handle_signal_action(
        self,
        direction: str,
        signal_level: int,
        signal_tg_name: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        price: float,
        dt_str: str,
        trend_htf: str,
        sl2_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
    ):
        with self._lock:
            pos = self.active_position
            p_int = int(round(price))
            e_int = int(round(entry_price))
            sl_int = int(round(sl_price))
            if self.tp_mode == "single":
                tp_int = int(round(tp2_price if tp2_price is not None else tp1_price))
                tp_label = "TP"
            else:
                tp_int = int(round(tp1_price))
                tp_label = "TP1"
            dir_label = (
                f"{'多單限價買' if self.entry_mode == 'limit' else '多單市價買'}"
                if direction == "LONG"
                else f"{'空單限價賣' if self.entry_mode == 'limit' else '空單市價賣'}"
            )

            contract_label = getattr(self.contract, "code", None) or self.contract_code
            pure_signal_text = (
                f"[{self.preset.upper()} | {contract_label} | {self.htf_minutes}M/{self.ltf_minutes}M]\n"
                f"觸發時間：{dt_str}\n"
                f"最新價格：{p_int}\n"
                f"大結構趨勢 ({self.htf_minutes}M)：{trend_htf}\n"
                f"🚨 訊號類型：{signal_tg_name}\n"
            )
            if self.sl_mode == "two_stage" and sl2_price is not None and not np.isnan(sl2_price):
                pure_signal_text += (
                    f"💡 {dir_label}：{e_int} | SL1：{sl_int} | SL2：{int(round(sl2_price))} | {tp_label}：{tp_int}"
                )
            else:
                pure_signal_text += f"💡 {dir_label}：{e_int} | SL：{sl_int} | {tp_label}：{tp_int}"
            self.notifier.send_signal_alert(pure_signal_text)

            is_closing = bool(pos and "pending_close" in pos and pos["pending_close"]["stage_type"] in ("SL", "FINAL", "REVERSE"))

            if pos is None or is_closing:
                gap_limit = float(getattr(_cfg, "MAX_GAP_FILTER_POINTS", MAX_GAP_FILTER_POINTS))
                if self.entry_mode == "market" and abs(price - entry_price) > gap_limit:
                    skip_msg = f"⏸️ [極端跳空過濾] 現價 {p_int} 距離委託價過遠（>{gap_limit:.0f}點），略過下單。"
                    logger.info(skip_msg)
                    self.notifier.send_settlement_alert(skip_msg)
                    return

                if is_closing:
                    pos["pending_new_order"] = {
                        "direction": direction,
                        "entry_price": entry_price,
                        "sl_price": sl_price,
                        "tp1_price": tp1_price,
                        "tp2_price": tp2_price,
                        "signal_level": signal_level,
                        "sl2_price": sl2_price,
                        "lots": self.order_lots,
                    }
                    logger.info(
                        f"🔄 [排隊進場] 舊倉正在平倉中，已將 {signal_level}★ {direction} 新訊號加入等待列。"
                    )
                else:
                    if self.pending_entry_order is not None:
                        if self.pending_entry_order["direction"] == direction:
                            logger.info("⏸️ 已有同方向限價掛單等待成交中，略過重複掛單。")
                            return
                        self._cancel_pending_entry_order("替換為反向新訊號")
                    self._place_simulated_2stage_order(
                        direction,
                        entry_price,
                        sl_price,
                        tp1_price,
                        signal_level=signal_level,
                        lots=self.order_lots,
                        sl2_price=sl2_price,
                        tp2_price=tp2_price,
                        current_price=price,
                    )
                return

            if "pending_close" in pos:
                logger.info(
                    f"⏸️ 持倉正在部分平倉中（{pos['pending_close']['stage_type']}），略過 {signal_level}★ 新訊號。"
                )
                return

            if pos.get("pending_addon") is not None:
                logger.info("⏸️ 已有加碼委託等待成交回報中，略過重複覆蓋。")
                return

            if direction == pos["direction"]:
                if (
                    self.add_on_mode
                    and pos.get("signal_level") == 1
                    and signal_level >= 2
                    and pos.get("addon_count", 0) == 0
                ):
                    self._add_on_position(
                        direction,
                        signal_tg_name,
                        entry_price,
                        sl_price,
                        tp1_price,
                        dt_str,
                        sl2_price,
                        tp2_price,
                        new_signal_level=signal_level,
                    )
                else:
                    logger.info(
                        f"⏸️ 已持同向倉中（{pos['direction']}／{pos.get('signal_level', '?')}★），略過 {signal_level}★ 同向訊號。"
                    )
                return

            if signal_level >= self.min_signal_level:
                self._reverse_position(
                    direction,
                    signal_tg_name,
                    entry_price,
                    sl_price,
                    tp1_price,
                    dt_str,
                    price,
                    sl2_price,
                    tp2_price,
                    signal_level=signal_level,
                )
                return

            logger.info(f"⏸️ 已持倉中（{pos['direction']}），反向訊號未達反手門檻，略過。")

    def _add_on_position(
        self,
        direction: str,
        signal_tg_name: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        dt_str: str,
        sl2_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
        new_signal_level: int = 2,
    ):
        pos = self.active_position
        if not pos:
            return
        add_lots = 1
        old_lots = int(pos.get("remaining_lots", pos.get("lots", self.order_lots)))

        if old_lots + add_lots > self.max_position_lots:
            logger.info(f"⏸️ [加碼上限] 目前 {old_lots} 口，達到上限 {self.max_position_lots} 口，略過。")
            return

        current_entry = pos.get("real_entry_price", pos["entry_price"])
        combined_entry = (current_entry * old_lots + entry_price * add_lots) / (old_lots + add_lots)
        combined_risk_points = abs(combined_entry - sl_price)
        _, max_allowed = resolve_sl_bounds(
            entry_price,
            sl_scale_mode=self.sl_scale_mode,
            min_sl_points=self.min_sl_points,
            max_sl_points=self.max_sl_points,
            min_sl_pct=self.min_sl_pct,
            max_sl_pct=self.max_sl_pct,
        )
        if combined_risk_points > max_allowed:
            logger.info(
                f"⏸️ [加碼風險上限] 加碼後均價風險 {combined_risk_points:.1f} 點 > 上限 {max_allowed:.1f} 點，略過加碼。"
            )
            return

        pos["_pre_addon_snapshot"] = {
            "lots": pos.get("lots"),
            "remaining_lots": pos.get("remaining_lots", None),
            "stage": pos.get("stage"),
            "sl": pos.get("sl"),
            "sl2": pos.get("sl2"),
            "sl1_hit": pos.get("sl1_hit", False),
            "tp1": pos.get("tp1"),
            "tp2": pos.get("tp2"),
            "signal_level": pos.get("signal_level"),
            "addon_count": pos.get("addon_count", 0),
        }

        new_lots = old_lots + add_lots
        pos["stage"] = 1
        pos["sl"] = sl_price
        pos["sl2"] = sl2_price if (sl2_price is not None and not np.isnan(sl2_price)) else sl_price
        pos["sl1_hit"] = False
        pos["tp1"] = tp1_price
        if tp2_price is not None:
            pos["tp2"] = tp2_price
        pos["signal_level"] = int(new_signal_level)
        pos["pending_addon"] = {"req_lots": add_lots, "filled_lots": 0, "base_lots": old_lots}

        logger.signal(f"🔼 [加倉觸發] {direction} 同方向加碼 {add_lots} 口（{old_lots}→{new_lots} 口）")

        if self.mode == "shioaji" and self.api is not None and self.contract is not None:
            try:
                act = sj.Action.Buy if direction == "LONG" else sj.Action.Sell
                use_limit = self.entry_mode == "limit"
                order = self.broker.build_order(
                    action=act,
                    quantity=add_lots,
                    price=int(round(entry_price)) if use_limit else 0,
                    use_limit=use_limit,
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="加碼單")
                if pos.get("pending_addon") is not None:
                    pos["pending_addon"]["trade"] = trade
                    pos["pending_addon"]["ordno"] = extract_trade_id(trade)
            except Exception as e:
                snap = pos.pop("_pre_addon_snapshot", None)
                pos.pop("pending_addon", None)
                if isinstance(snap, dict):
                    for k, v in snap.items():
                        if v is None and k == "remaining_lots":
                            pos.pop("remaining_lots", None)
                        else:
                            pos[k] = v
                logger.error(f"❌ [Shioaji 加碼下單失敗，已回滾部位]: {e}")
        else:
            msg = {"action": "Buy" if direction == "LONG" else "Sell", "price": entry_price, "quantity": add_lots}
            os_cls = getattr(sj, "OrderState", None) or getattr(sc, "OrderState", None)
            deal_state = getattr(os_cls, "FuturesDeal", 10)
            self._on_order_callback(deal_state, msg)

    def _reverse_position(
        self,
        direction: str,
        signal_tg_name: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        dt_str: str,
        price: float,
        sl2_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
        signal_level: int = 1,
    ):
        pos = self.active_position
        if not pos:
            return
        lots = int(pos.get("remaining_lots", pos.get("lots", self.order_lots)))
        pos["pending_reverse_order"] = {
            "direction": direction,
            "entry_price": entry_price,
            "sl_price": sl_price,
            "sl2_price": sl2_price,
            "tp1_price": tp1_price,
            "tp2_price": tp2_price,
            "signal_level": signal_level,
            "lots": self.order_lots,
        }
        self._send_close_order(
            lots,
            "REVERSE",
            f"🔄 偵測到反方向 {signal_level}★ 訊號（{signal_tg_name}），強制平倉反手",
        )

    def _place_simulated_2stage_order(
        self,
        direction: str,
        entry_price: float,
        sl_price: float,
        tp1_price: float,
        signal_level: int = 1,
        lots: Optional[int] = None,
        sl2_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
        current_price: Optional[float] = None,
    ):
        eff_lots = int(lots if lots is not None else self.order_lots)
        gap_limit = float(getattr(_cfg, "MAX_GAP_FILTER_POINTS", MAX_GAP_FILTER_POINTS))
        if (
            self.entry_mode == "market"
            and current_price is not None
            and abs(current_price - entry_price) > gap_limit
        ):
            logger.warning(
                f"⏸️ [跳空過濾] 現價 {current_price:.1f} 與委託價 {entry_price:.1f} 差距 > {gap_limit:.0f} 點，取消開倉。"
            )
            return

        e_int = int(round(entry_price))
        sl_int = int(round(sl_price))
        if self.tp_mode == "single":
            tp_int = int(round(tp2_price if tp2_price is not None else tp1_price))
            tp_label = "TP"
        else:
            tp_int = int(round(tp1_price))
            tp_label = "TP1"
        mode_tag = "限價" if self.entry_mode == "limit" else "市價"
        contract_label = getattr(self.contract, "code", None) or self.contract_code

        logger.info(
            f"🤖 [{contract_label} {mode_tag}下單觸發 | {self.preset}] 發起 {eff_lots} 口 {direction} 委託 | "
            f"{mode_tag}: {e_int}, SL: {sl_int}, {tp_label}: {tp_int}"
        )

        pos_data = {
            "direction": direction,
            "entry_price": entry_price,
            "sl": sl_price,
            "sl2": sl2_price if sl2_price is not None else sl_price,
            "sl1_hit": False,
            "tp1": tp1_price,
            "tp2": tp2_price if tp2_price is not None else tp1_price,
            "stage": 1,
            "signal_level": signal_level,
            "lots": eff_lots,
            "target_lots": eff_lots,
            "entry_filled_lots": 0,
            "entry_fill_value": 0.0,
            "entry_notice_sent": False,
            "addon_count": 0,
            "bars_pending": 0,
        }

        if self.entry_mode == "limit":
            self.pending_entry_order = pos_data
            self.mock_pending_order = pos_data
            if self.mode == "mock" or self.api is None or self.contract is None:
                logger.info(f"⏸️ [Mock Limit] 限價單已加入模擬掛單佇列: {direction} @ {e_int}")
                return
            try:
                act = sj.Action.Buy if direction == "LONG" else sj.Action.Sell
                order = self.broker.build_order(
                    action=act, quantity=eff_lots, price=e_int, use_limit=True
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="限價進場單")
                if self.pending_entry_order is not None:
                    self.pending_entry_order["trade"] = trade
                    self.pending_entry_order["ordno"] = extract_trade_id(trade)
                logger.signal(f"✅ [Shioaji 限價進場委託已送出 @ {e_int}] 等待成交回報...")
            except Exception as e:
                if self.pending_entry_order is pos_data:
                    self.pending_entry_order = None
                    self.mock_pending_order = None
                logger.error(f"❌ [Shioaji 限價進場下單失敗]: {e}")
            return

        self.active_position = pos_data
        if self.mode == "shioaji" and self.api is not None and self.contract is not None:
            try:
                act = sj.Action.Buy if direction == "LONG" else sj.Action.Sell
                order = self.broker.build_order(
                    action=act, quantity=eff_lots, price=0, use_limit=False
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="市價進場單")
                if self.active_position is pos_data:
                    pos_data["entry_trade"] = trade
                    pos_data["entry_ordno"] = extract_trade_id(trade)
                logger.signal("✅ [Shioaji 市價進場委託已送出] 等待成交回報...")
            except Exception as e:
                if self.active_position is pos_data and pos_data.get("entry_filled_lots", 0) == 0:
                    self.active_position = None
                logger.error(f"❌ [Shioaji 市價進場下單失敗]: {e}")
        else:
            msg = {
                "action": "Buy" if direction == "LONG" else "Sell",
                "price": entry_price,
                "quantity": eff_lots,
            }
            os_cls = getattr(sj, "OrderState", None) or getattr(sc, "OrderState", None)
            deal_state = getattr(os_cls, "FuturesDeal", 10)
            self._on_order_callback(deal_state, msg)

    def _calc_pnl(self, entry_price: float, exit_price: float, direction: str, lots: int) -> Tuple[float, float]:
        slippage_pts = (
            0.0
            if (self.mode == "shioaji" and self.api is not None and self.contract is not None)
            else ROUNDTRIP_SLIPPAGE_PTS
        )
        res = calculate_futures_pnl(
            entry_price=float(entry_price),
            exit_price=float(exit_price),
            direction=direction,
            lots=int(lots),
            point_value=float(self.point_value),
            roundtrip_slippage_points=slippage_pts,
            commission_per_side=float(self.commission),
            tax_rate=float(self.tax_rate),
        )
        return res["net_points"], res["net_pnl"]

    @staticmethod
    def _remove_closed_entry_basis(pos: dict, entry_price: float, closed_lots: int) -> None:
        filled_lots = max(0, pos.get("entry_filled_lots", 0) - closed_lots)
        fill_value = max(0.0, pos.get("entry_fill_value", 0.0) - entry_price * closed_lots)
        pos["entry_filled_lots"] = filled_lots
        pos["entry_fill_value"] = fill_value
        if filled_lots:
            pos["real_entry_price"] = fill_value / filled_lots

    def _send_close_order(self, lots: int, stage_type: str, reason: str) -> bool:
        pos = self.active_position
        if not pos:
            return False

        if self.mode == "shioaji":
            filled_lots = int(pos.get("entry_filled_lots", 0) or 0)
            if filled_lots <= 0:
                if pos.get("entry_trade") is not None and self.api is not None:
                    try:
                        self.broker.cancel_order(pos["entry_trade"])
                    except Exception:
                        pass
                logger.warning(f"⚠️ 進場單尚未成交任何口數，取消委託並清除本地部位，不送平倉單 ({reason})")
                self.active_position = None
                return False
            if lots > filled_lots:
                logger.warning(f"⚠️ 平倉請求 {lots} 口超過實有 {filled_lots} 口，已鉗制為 {filled_lots} 口。")
                lots = filled_lots
                pos["lots"] = filled_lots
                if "remaining_lots" in pos:
                    pos["remaining_lots"] = filled_lots
            if (
                pos.get("target_lots")
                and filled_lots < pos["target_lots"]
                and pos.get("entry_trade") is not None
                and self.api is not None
            ):
                try:
                    self.broker.cancel_order(pos["entry_trade"])
                except Exception:
                    pass
            addon_info = pos.get("pending_addon")
            if addon_info is not None:
                if addon_info.get("trade") is not None and self.api is not None:
                    try:
                        self.broker.cancel_order(addon_info["trade"])
                    except Exception as e:
                        logger.warning(f"撤銷在途加碼委託失敗 ({reason}): {e}")
                if addon_info.get("ordno"):
                    pos.setdefault("_cancelled_addon_ordnos", set()).add(addon_info["ordno"])
                pos.pop("pending_addon", None)
                pos.pop("_pre_addon_snapshot", None)

        if lots <= 0:
            return False

        pos["pending_close"] = {
            "req_lots": lots,
            "filled_lots": 0,
            "total_value": 0.0,
            "stage_type": stage_type,
            "reason": reason,
        }

        if self.mode == "shioaji" and self.api is not None and self.contract is not None:
            try:
                act = sj.Action.Sell if pos["direction"] == "LONG" else sj.Action.Buy
                order = self.broker.build_order(
                    action=act, quantity=lots, price=0, use_limit=False
                )
                trade = self._place_shioaji_order_with_retry(order, purpose="平倉單")
                if "pending_close" in pos:
                    pos["pending_close"]["ordno"] = extract_trade_id(trade)
                logger.signal(f"✅ [Shioaji 平倉委託已送出] 等待成交回報... (原因: {reason})")
                return True
            except Exception as e:
                pos.pop("pending_close", None)
                if stage_type == "SL1":
                    pos["sl1_hit"] = False
                logger.error(f"❌ [Shioaji 平倉單下單失敗]: {e}")
                self.notifier.send_settlement_alert(
                    f"🚨 <b>[Shioaji 平倉委託失敗警報]</b>\n原因：{reason}\n錯誤：<code>{e}</code>"
                )
                return False
        else:
            sim_price = pos["entry_price"]
            if stage_type in ("SL", "SL1") or "SL" in reason:
                sim_price = (
                    pos.get("sl2", pos.get("sl", pos["entry_price"]))
                    if "SL2" in reason
                    else pos.get("sl", pos["entry_price"])
                )
            elif stage_type == "TP1" or "TP1" in reason:
                sim_price = pos.get("tp1", pos["entry_price"])
            elif "單一停利" in reason or "目標" in reason or "TP" in reason:
                sim_price = pos.get("tp2", pos.get("tp1", pos["entry_price"]))
            else:
                latest_p = self._latest_price()
                if latest_p is not None:
                    sim_price = latest_p
            if pd.isna(sim_price):
                latest_p = self._latest_price()
                if latest_p is not None:
                    sim_price = latest_p

            msg = {
                "action": "Sell" if pos["direction"] == "LONG" else "Buy",
                "price": sim_price,
                "quantity": lots,
            }
            os_cls = getattr(sj, "OrderState", None) or getattr(sc, "OrderState", None)
            deal_state = getattr(os_cls, "FuturesDeal", 10)
            self._on_order_callback(deal_state, msg)
            return True

    def _evaluate_price_exits(
        self, high: float, low: float, ref_dt: datetime.datetime, is_tick: bool = False
    ) -> bool:
        pos = self.active_position
        if pos is None or "pending_close" in pos:
            return True

        if is_tick:
            if self.mode == "shioaji" and int(pos.get("entry_filled_lots", 0) or 0) <= 0:
                return True
            if pos.get("pending_addon") is not None:
                return True

        filled_lots = int(pos.get("entry_filled_lots", 0) or 0)
        use_filled = self.mode == "shioaji" and filled_lots > 0

        if self.isq_mode:
            bar_time = ref_dt.time() if hasattr(ref_dt, "time") else ref_dt
            bar_sec = bar_time.hour * 3600 + bar_time.minute * 60 + bar_time.second
            if self.isq_start_sec <= bar_sec <= self.isq_end_sec:
                close_lots = filled_lots if use_filled else int(pos.get("remaining_lots", pos.get("lots", 0)))
                if close_lots > 0:
                    self._send_close_order(
                        close_lots,
                        "FINAL",
                        f"⏰ 當沖強制平倉 ({INTRADAY_EXIT_START}-{INTRADAY_EXIT_END})",
                    )
                return True

        total_lots = filled_lots if use_filled else int(pos.get("lots", self.order_lots))
        direction = pos["direction"]

        if pos["stage"] == 1:
            has_sl2 = (
                self.sl_mode == "two_stage"
                and pos.get("sl2") is not None
                and not pd.isna(pos["sl2"])
            )
            has_distinct_sl2 = has_sl2 and not math.isclose(
                float(pos["sl2"]), float(pos["sl"]), abs_tol=1e-9
            )

            if not pos.get("sl1_hit", False):
                if _engine_stop_hit_range(direction, pos["sl"], high, low):
                    is_sl2_also_hit = (
                        _engine_stop_hit_range(direction, pos["sl2"], high, low)
                        if has_distinct_sl2
                        else True
                    )
                    if has_distinct_sl2 and not is_sl2_also_hit:
                        close_lots = math.ceil(total_lots / 2)
                        if close_lots >= total_lots:
                            self._send_close_order(total_lots, "SL", "🛑 觸及 SL 停損價 (部位不足，全數停損)")
                        else:
                            pos["sl1_hit"] = True
                            self._send_close_order(close_lots, "SL1", "🛑 觸及 SL1 停損價 (分批停損)")
                        return True
                    reason = (
                        "🛑 觸及 SL2 停損價 (全數停損)"
                        if (has_distinct_sl2 and is_sl2_also_hit)
                        else "🛑 觸及 SL 停損價"
                    )
                    self._send_close_order(total_lots, "SL", reason)
                    return True
            else:
                if has_sl2 and _engine_stop_hit_range(direction, pos["sl2"], high, low):
                    remain_lots = int(pos.get("remaining_lots", total_lots - math.ceil(total_lots / 2)))
                    if remain_lots > 0:
                        self._send_close_order(remain_lots, "FINAL", "🛑 觸及 SL2 停損價 (最終停損)")
                    return True

            if self.tp_mode == "two_stage":
                if _engine_target_hit_range(direction, pos["tp1"], high, low):
                    if pos.get("sl1_hit", False):
                        remain_lots = int(pos.get("remaining_lots", total_lots - math.ceil(total_lots / 2)))
                        if remain_lots > 0:
                            self._send_close_order(remain_lots, "FINAL", "🎯 觸及 TP1 目標 (剩餘部位全平)")
                        return True
                    close_lots = math.ceil(total_lots / 2)
                    remain_lots = total_lots - close_lots
                    stage = "FINAL" if remain_lots <= 0 else "TP1"
                    reason = "🎯 到達 TP1 第一目標 (分批停利)" if remain_lots > 0 else "🎯 到達 TP1 (全平)"
                    self._send_close_order(close_lots, stage, reason)
                    return True
            else:
                tp_target = pos.get("tp2", pos["tp1"])
                if pd.isna(tp_target):
                    tp_target = pos["tp1"]
                if _engine_target_hit_range(direction, tp_target, high, low):
                    remain_lots = int(pos.get("remaining_lots", total_lots))
                    if remain_lots > 0:
                        self._send_close_order(remain_lots, "FINAL", "🎯 觸及單一停利目標 (全平)")
                    return True
            return True

        if pos["stage"] == 2 and self.tp_mode == "two_stage":
            if _engine_stop_hit_range(direction, pos["sl"], high, low):
                remain_lots = int(pos.get("remaining_lots", total_lots - math.ceil(total_lots / 2)))
                if remain_lots > 0:
                    self._send_close_order(remain_lots, "FINAL", "🛑 觸及進場保本價")
                return True
            return False

        return True

    def _check_tick_settlement(self, price: float, dt: datetime.datetime) -> None:
        self._evaluate_price_exits(high=price, low=price, ref_dt=dt, is_tick=True)

    def _check_position_settlement(self, last_ltf_bar: Any):
        ref_ts = last_ltf_bar.get("last_1m_ts", last_ltf_bar["ts"])
        if self._evaluate_price_exits(
            high=float(last_ltf_bar["high"]),
            low=float(last_ltf_bar["low"]),
            ref_dt=pd.to_datetime(ref_ts).to_pydatetime(),
            is_tick=False,
        ):
            return

        pos = self.active_position
        if pos is None or "pending_close" in pos:
            return

        total_lots = int(pos.get("lots", self.order_lots))
        if pos["stage"] == 2 and self.tp_mode == "two_stage":
            is_bull_any, is_bear_any = runner_reverse_flags(
                bool(last_ltf_bar.get("cisd_bullish", False)),
                bool(last_ltf_bar.get("cisd_bearish", False)),
                bool(last_ltf_bar["mss_bullish"]),
                bool(last_ltf_bar["mss_bearish"]),
                bool(last_ltf_bar["sweep_low"]),
                bool(last_ltf_bar["sweep_high"]),
            )
            closed = False
            reason = ""
            if pos["direction"] == "LONG" and is_bear_any:
                reason, closed = f"🚨 檢測到反向空頭 {self.ltf_minutes}M SMC 訊號", True
            elif pos["direction"] == "SHORT" and is_bull_any:
                reason, closed = f"🚨 檢測到反向多頭 {self.ltf_minutes}M SMC 訊號", True

            if closed:
                remain_lots = int(pos.get("remaining_lots", total_lots - math.ceil(total_lots / 2)))
                if remain_lots > 0:
                    self._send_close_order(remain_lots, "FINAL", reason)
