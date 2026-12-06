import threading
from typing import Any, Callable, Dict, Optional, Tuple

import shioaji as sj
import shioaji.constant as sc

from smc_trader.config import CONTRACT_CODE, SHIOAJI_SIMULATION
from smc_trader.data_provider import resolve_shioaji_contract
from smc_trader.logger import get_logger

for _const_name in ("Action", "OrderType", "FuturesPriceType", "StockPriceType", "QuoteType", "OrderState"):
    if not hasattr(sj, _const_name) and hasattr(sc, _const_name):
        setattr(sj, _const_name, getattr(sc, _const_name))

logger = get_logger()


def normalize_action(action: Any) -> Optional[str]:
    if action is None:
        return None
    val = getattr(action, "value", None)
    s = str(val if val is not None else action).strip()
    if "." in s:
        s = s.split(".")[-1]
    low = s.lower()
    if low in ("buy", "b"):
        return "Buy"
    if low in ("sell", "s"):
        return "Sell"
    return None


def extract_order_id(msg: Dict[str, Any]) -> Optional[str]:
    if not isinstance(msg, dict):
        return None
    order_part = msg.get("order") if isinstance(msg.get("order"), dict) else {}
    status_part = msg.get("status") if isinstance(msg.get("status"), dict) else {}
    for cand in (
        order_part.get("id"),
        order_part.get("ordno"),
        status_part.get("id"),
        msg.get("id"),
        msg.get("ordno"),
    ):
        if cand is not None and str(cand).strip() != "":
            return str(cand)
    return None


def extract_trade_id(trade: Any) -> Optional[str]:
    if trade is None:
        return None
    order = getattr(trade, "order", None)
    status = getattr(trade, "status", None)
    for cand in (
        getattr(order, "id", None),
        getattr(order, "ordno", None),
        getattr(status, "id", None),
    ):
        if cand is not None and str(cand).strip() != "":
            return str(cand)
    return None


def is_order_rejected_or_cancelled(msg: Dict[str, Any]) -> Tuple[bool, str]:
    if not isinstance(msg, dict):
        return False, ""
    st = msg.get("status")
    st_name = ""
    if isinstance(st, dict):
        st_name = str(st.get("status") or st.get("state") or "")
    elif st is not None:
        st_name = str(getattr(st, "name", st))

    op = msg.get("operation") if isinstance(msg.get("operation"), dict) else {}
    op_code = str(op.get("op_code", "")).strip()
    op_type = str(op.get("op_type", "")).strip()
    op_msg = str(op.get("op_msg", "")).strip()

    norm = st_name.strip().lower()
    if "." in norm:
        norm = norm.split(".")[-1]
    if norm in ("cancelled", "canceled", "failed", "inactive", "rejected", "error"):
        return True, op_msg or st_name
    if op_code and op_code != "00":
        return True, op_msg or f"op_code={op_code}"
    if op_type.lower() in ("failed", "reject", "rejected"):
        return True, op_msg or op_type
    return False, ""


def extract_msg_contract_code(msg: Dict[str, Any]) -> str:
    """從 Shioaji FuturesOrder / FuturesDeal 回報字典取出商品代碼（若測試模擬未提供則回傳空字串）。"""
    if not isinstance(msg, dict):
        return ""
    c_part = msg.get("contract")
    if isinstance(c_part, dict) and c_part.get("code"):
        return str(c_part["code"]).strip().upper()
    for k in ("full_code", "code"):
        if msg.get(k):
            return str(msg[k]).strip().upper()
    return ""


class ShioajiBroker:
    """封裝 Shioaji API 連線、合約解析與 TXF 防護、跨合約回報隔離、重登下單與真實部位查詢。"""

    def __init__(
        self,
        contract_code: str = CONTRACT_CODE,
        api_key: str = "",
        secret_key: str = "",
        lock: Optional[threading.RLock] = None,
    ):
        self.contract_code = str(contract_code or CONTRACT_CODE).strip().upper()
        self.api_key = api_key
        self.secret_key = secret_key
        self._lock = lock or threading.RLock()
        self.api: Optional[Any] = None
        self.contract: Optional[Any] = None

    def resolve_contract(self, api: Any, symbol: Optional[str] = None) -> Any:
        target = symbol or self.contract_code or CONTRACT_CODE
        if str(target).upper().startswith("TXF"):
            raise ValueError(f"禁止解析大台合約 {target}，僅允許微台/小台合約")
        contract = resolve_shioaji_contract(api, target)
        if contract is not None:
            code = str(getattr(contract, "code", "")).upper()
            if code.startswith("TXF"):
                raise ValueError(f"合約解析違規回傳大台 {code}，已拒絕下單")
        return contract

    def target_contract_prefixes(self) -> Tuple[str, ...]:
        """回傳本實例專屬之期貨商品前綴，確保同帳號雙開 MXF 與 TMF 時回報與對帳完全隔離。"""
        if self.contract_code.startswith("TMF"):
            prefixes: Tuple[str, ...] = ("TMF",)
        else:
            prefixes = ("MXF", "MTX")
        if self.contract is not None:
            c_code = str(getattr(self.contract, "code", "")).upper()
            if c_code[:3] in ("MXF", "MTX", "TMF"):
                prefixes = tuple(dict.fromkeys((c_code[:3], *prefixes)))
        return prefixes

    def is_msg_for_this_contract(self, msg: Dict[str, Any]) -> bool:
        """檢查委託／成交回報是否屬於本實例監控的商品代碼；未帶代碼的模擬字典預設放行。"""
        msg_code = extract_msg_contract_code(msg)
        if not msg_code:
            return True
        return msg_code.startswith(self.target_contract_prefixes())

    def safe_logout(self) -> None:
        with self._lock:
            api = self.api
        if api is not None:
            try:
                api.logout()
            except Exception:
                pass

    def connect(
        self,
        is_reconnect: bool,
        on_order_callback: Callable[[Any, dict], None],
        on_tick_callback: Callable[[float, int, Any], None],
        clear_current_bar_fn: Optional[Callable[[], None]] = None,
    ) -> Any:
        if not self.api_key or not self.secret_key:
            raise ValueError("Shioaji 登入資訊不足，請設定 api_key 與 secret_key")

        with self._lock:
            if is_reconnect:
                self.safe_logout()
                if clear_current_bar_fn is not None:
                    clear_current_bar_fn()

            api = sj.Shioaji(simulation=SHIOAJI_SIMULATION)
            api.login(api_key=self.api_key, secret_key=self.secret_key, receive_window=60000)
            api.set_order_callback(on_order_callback)

            contract = self.resolve_contract(api, self.contract_code)
            if contract is None:
                raise ValueError(f"找不到 {self.contract_code} 期貨合約")

            self.api = api
            self.contract = contract

            @api.on_tick_fop_v1()
            def on_tick(exchange, tick):
                try:
                    if getattr(tick, "simtrade", 0):
                        return
                    on_tick_callback(float(tick.close), int(tick.volume), tick.datetime)
                except Exception as e:
                    logger.exception(f"處理即時 Tick 時發生例外，本筆 tick 已略過: {e}")

            api.quote.subscribe(contract, quote_type=sj.QuoteType.Tick)
            return contract

    def build_order(
        self,
        action: Any,
        quantity: int,
        price: int = 0,
        use_limit: bool = False,
    ) -> Any:
        if self.api is None:
            raise RuntimeError("Shioaji API 尚未初始化")
        if hasattr(sj, "FuturesPriceType"):
            price_type = sj.FuturesPriceType.LMT if use_limit else sj.FuturesPriceType.MKT
        else:
            price_type = sj.StockPriceType.LMT if use_limit else sj.StockPriceType.MKT
        return self.api.Order(
            action=action,
            price=int(price) if use_limit else 0,
            quantity=int(quantity),
            order_type=sj.OrderType.ROD,
            price_type=price_type,
        )

    def place_order_with_retry(
        self,
        order: Any,
        purpose: str = "委託",
        reconnect_fn: Optional[Callable[[], None]] = None,
    ) -> Any:
        with self._lock:
            if self.api is None or self.contract is None:
                raise RuntimeError("Shioaji API 或合約尚未初始化")

            max_attempts = 2
            for attempt in range(1, max_attempts + 1):
                try:
                    return self.api.place_order(self.contract, order)
                except Exception as e:
                    err_str = str(e)
                    is_auth_error = any(
                        kw in err_str
                        for kw in ("401", "Token is expired", "Session error", "SessionNotEstablished", "NotReady")
                    )
                    if is_auth_error and attempt < max_attempts and reconnect_fn is not None:
                        logger.warning(
                            f"⚠️ [Shioaji 下單攔截] {purpose} 送出時發生認證異常 ({err_str})，正在自動重登重試..."
                        )
                        reconnect_fn()
                        continue
                    raise

    def cancel_order(self, trade: Any) -> None:
        if self.api is not None and trade is not None:
            self.api.cancel_order(trade)

    def query_net_position(self) -> Optional[Tuple[Optional[str], int, float]]:
        """向券商查詢目前合約前綴下之淨部位，回傳 (direction|None, lots, avg_price)；查詢失敗回傳 None。"""
        with self._lock:
            api = self.api
            if api is None or not hasattr(api, "list_positions"):
                return None

            account = getattr(api, "futopt_account", None)
            if hasattr(api, "update_status"):
                try:
                    api.update_status(account)
                except Exception as e:
                    logger.warning(f"對帳前 update_status 略過: {e}")

            try:
                positions = api.list_positions(account) if account is not None else api.list_positions()
            except Exception as e:
                logger.warning(f"查詢 Shioaji 真實部位失敗，略過對帳: {e}")
                return None

            target_prefixes = self.target_contract_prefixes()
            long_qty = 0
            long_val = 0.0
            short_qty = 0
            short_val = 0.0
            for p in positions or []:
                p_code = str(getattr(p, "code", "")).upper()
                if p_code and not p_code.startswith(target_prefixes):
                    continue
                qty = int(getattr(p, "quantity", 0) or 0)
                if qty <= 0:
                    continue
                price = float(getattr(p, "price", 0.0) or 0.0)
                act = normalize_action(getattr(p, "direction", None))
                if act == "Buy":
                    long_qty += qty
                    long_val += price * qty
                elif act == "Sell":
                    short_qty += qty
                    short_val += price * qty

            net_qty = long_qty - short_qty
            if net_qty > 0:
                return "LONG", net_qty, (long_val / long_qty) if long_qty > 0 else 0.0
            if net_qty < 0:
                return "SHORT", abs(net_qty), (short_val / short_qty) if short_qty > 0 else 0.0
            return None, 0, 0.0
