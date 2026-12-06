import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from smc_trader.config import (
    COMMISSION_FEE,
    DEFAULT_PRESET,
    ENTRY_WINDOW_END,
    ENTRY_WINDOW_START,
    FUTURES_POINT_VALUE,
    FUTURES_TAX_RATE,
    INITIAL_CAPITAL,
    INTRADAY_EXIT_END,
    INTRADAY_EXIT_START,
    MICRO_COMMISSION_FEE,
    MICRO_TX_POINT_VALUE,
    SLIPPAGE_POINTS,
    get_preset_config,
)
from smc_trader.engine import (
    EngineRuleConfig,
    aligned_entry_signal,
    entry_block_reason,
    runner_reverse_flags,
    stop_hit as _engine_stop_hit,
    target_hit as _engine_target_hit,
)
from smc_trader.risk import calculate_futures_pnl, compute_sl_tp_levels


class Backtester:
    """1M OHLC 路徑撮合回測引擎（支援 cand0 / cand1 / cand2 Preset 與百分比／固定點數止損）。"""

    def __init__(
        self,
        preset: str = DEFAULT_PRESET,
        initial_capital: float = INITIAL_CAPITAL,
        point_value: float = FUTURES_POINT_VALUE,
        slippage: float = SLIPPAGE_POINTS,
        commission: Optional[float] = None,
        default_rr: Optional[float] = None,
        max_pending_bars: Optional[int] = None,
        max_sl_points: Optional[float] = None,
        time_filter: Optional[bool] = None,
        entry_mode: Optional[str] = None,
        sl_mode: Optional[str] = None,
        tp_mode: Optional[str] = None,
        isq_mode: Optional[bool] = None,
        add_on_mode: Optional[bool] = None,
        max_sl2_points: Optional[float] = None,
        addon_independent_legs: bool = False,
        tax_rate: float = FUTURES_TAX_RATE,
        tp1_rr: Optional[float] = None,
        min_sl_points: Optional[float] = None,
        sl_scale_mode: Optional[str] = None,
        min_sl_pct: Optional[float] = None,
        max_sl_pct: Optional[float] = None,
        order_lots: Optional[int] = None,
        max_position_lots: Optional[int] = None,
        intrabar_path: str = "ohlc",
        min_signal_level: Optional[int] = None,
        htf_minutes: Optional[int] = None,
        ltf_minutes: Optional[int] = None,
    ):
        if intrabar_path not in ("ohlc", "reverse_ohlc"):
            raise ValueError(
                f"intrabar_path must be 'ohlc' or 'reverse_ohlc', got {intrabar_path!r}"
            )
        pcfg = get_preset_config(
            preset,
            htf_minutes=htf_minutes,
            ltf_minutes=ltf_minutes,
            default_rr=default_rr,
            tp1_rr=tp1_rr,
            max_pending_bars=max_pending_bars,
            min_sl_points=min_sl_points,
            max_sl_points=max_sl_points,
            sl_scale_mode=sl_scale_mode,
            min_sl_pct=min_sl_pct,
            max_sl_pct=max_sl_pct,
            time_filter=time_filter,
            entry_mode=entry_mode,
            sl_mode=sl_mode,
            tp_mode=tp_mode,
            isq_mode=isq_mode,
            add_on_mode=add_on_mode,
            order_lots=order_lots,
            max_position_lots=max_position_lots,
            min_signal_level=min_signal_level,
        )

        self.preset = pcfg["preset_name"]
        self.preset_label = pcfg["label"]
        self.htf_minutes = int(pcfg["htf_minutes"])
        self.ltf_minutes = int(pcfg["ltf_minutes"])

        self.initial_capital = float(initial_capital)
        self.point_value = float(point_value)
        self.slippage = float(slippage)
        if commission is not None:
            self.commission = float(commission)
        elif math.isclose(self.point_value, MICRO_TX_POINT_VALUE, abs_tol=1e-6):
            self.commission = float(MICRO_COMMISSION_FEE)
        else:
            self.commission = float(COMMISSION_FEE)
        self.tax_rate = float(tax_rate)

        self.default_rr = float(pcfg["default_rr"])
        self.tp1_rr = float(pcfg["tp1_rr"])
        self.max_pending_bars = int(pcfg["max_pending_bars"])
        self.min_sl_points = float(pcfg["min_sl_points"])
        self.max_sl_points = float(pcfg["max_sl_points"])
        self.max_sl2_points = (
            float(max_sl2_points) if max_sl2_points is not None else self.max_sl_points
        )
        self.sl_scale_mode = str(pcfg["sl_scale_mode"])
        self.min_sl_pct = float(pcfg["min_sl_pct"])
        self.max_sl_pct = float(pcfg["max_sl_pct"])

        self.time_filter = bool(pcfg["time_filter"])
        self.entry_mode = str(pcfg["entry_mode"])
        self.sl_mode = str(pcfg["sl_mode"])
        self.tp_mode = str(pcfg["tp_mode"])
        self.isq_mode = bool(pcfg["isq_mode"])
        self.add_on_mode = bool(pcfg["add_on_mode"])
        self.addon_independent_legs = bool(addon_independent_legs)
        self.order_lots = int(pcfg["order_lots"])
        self.max_position_lots = int(pcfg["max_position_lots"])
        self.intrabar_path = intrabar_path
        self.min_signal_level = int(pcfg["min_signal_level"])

        start_h, start_m = map(int, INTRADAY_EXIT_START.split(":"))
        end_h, end_m = map(int, INTRADAY_EXIT_END.split(":"))
        self.isq_start_sec = (start_h * 60 + start_m) * 60
        self.isq_end_sec = (end_h * 60 + end_m) * 60
        start_h, start_m = map(int, ENTRY_WINDOW_START.split(":"))
        end_h, end_m = map(int, ENTRY_WINDOW_END.split(":"))
        self.entry_start_sec = (start_h * 60 + start_m) * 60
        self.entry_end_sec = (end_h * 60 + end_m) * 60
        self.rule_cfg = EngineRuleConfig(
            htf_minutes=self.htf_minutes,
            ltf_minutes=self.ltf_minutes,
            entry_mode=self.entry_mode,
            sl_mode=self.sl_mode,
            tp_mode=self.tp_mode,
            isq_mode=self.isq_mode,
            time_filter=self.time_filter,
            skip_session_end=bool(pcfg["skip_session_end"]),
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
        self.reset()

    def reset(self) -> None:
        self.balance = self.initial_capital
        self.trades: List[Dict[str, Any]] = []
        self.pending_orders: List[Dict[str, Any]] = []
        self.positions: List[Dict[str, Any]] = []
        self._next_position_id = 1

    @staticmethod
    def _as_lots(qty: float) -> int:
        lots = int(qty)
        if qty != lots or lots < 0:
            raise ValueError(f"quantity must be a non-negative integer lot count, got {qty!r}")
        return lots

    def _close_qty(self, pos: Dict[str, Any], price: float, qty: int, reason: str, ts: Any) -> int:
        lots = min(self._as_lots(qty), self._as_lots(pos["qty"]))
        if lots == 0:
            return 0

        pnl_res = calculate_futures_pnl(
            entry_price=pos["entry_price"],
            exit_price=price,
            direction=pos["direction"],
            lots=lots,
            point_value=self.point_value,
            roundtrip_slippage_points=2.0 * self.slippage,
            commission_per_side=self.commission,
            tax_rate=self.tax_rate,
        )
        gross_points = pnl_res["gross_points"]
        net_points = pnl_res["net_points"]
        commission_cost = pnl_res["commission_cost"]
        tax_cost = pnl_res["tax_cost"]
        trading_cost = pnl_res["trading_cost"]
        pnl = pnl_res["net_pnl"]
        self.balance += pnl

        risk_points = abs(pos["entry_price"] - pos.get("initial_sl", pos["sl1"]))
        self.trades.append(
            {
                "position_id": pos.get("position_id", 0),
                "direction": pos["direction"],
                "entry_type": pos.get("entry_type", "UNKNOWN"),
                "signal_level": pos.get("signal_level", 1),
                "entry_time": pos.get("entry_time", ts),
                "entry_price": pos["entry_price"],
                "exit_time": ts,
                "exit_price": price,
                "exit_type": reason,
                "qty": lots,
                "gross_points": gross_points,
                "net_points": net_points,
                "point_value": self.point_value,
                "slippage_points_per_side": self.slippage,
                "commission_per_side": self.commission,
                "commission_cost": commission_cost,
                "tax_cost": tax_cost,
                "trading_cost": trading_cost,
                "pnl": pnl,
                "balance_after": self.balance,
                "rr_achieved": abs(net_points / risk_points) if risk_points else 0.0,
            }
        )
        pos["qty"] -= lots
        return lots

    def _make_position(self, order: Dict[str, Any], fill_price: float, ts: Any) -> Dict[str, Any]:
        pos_id = self._next_position_id
        self._next_position_id += 1
        return {
            "position_id": pos_id,
            "direction": order["direction"],
            "entry_type": order.get("entry_type", "UNKNOWN"),
            "qty": int(order["qty"]),
            "entry_price": fill_price,
            "sl1": order["sl1"],
            "sl2": order["sl2"],
            "initial_sl": order["sl1"],
            "tp1": order["tp1"],
            "tp2": order["tp2"],
            "stage_sl": 1,
            "stage_tp": 1,
            "signal_level": order["signal_level"],
            "addon_count": order.get("addon_count", 0),
            "entry_time": order.get("entry_time", ts),
        }

    def _final_stop_price(self, pos: Dict[str, Any]) -> float:
        return pos["sl2"] if self.sl_mode == "two_stage" else pos["sl1"]

    def _first_stage_lots(self, pos: Dict[str, Any]) -> int:
        return math.ceil(self._as_lots(pos["qty"]) / 2.0)

    def _trigger_position_at_price(self, pos: Dict[str, Any], price: float, ts: Any) -> None:
        if pos["qty"] <= 0:
            return

        direction = pos["direction"]
        final_stop = self._final_stop_price(pos)
        if _engine_stop_hit(direction, final_stop, price):
            self._close_qty(pos, price, pos["qty"], "SL_Full", ts)
            return

        if self.sl_mode == "two_stage" and pos["stage_sl"] == 1 and _engine_stop_hit(direction, pos["sl1"], price):
            close_lots = self._first_stage_lots(pos)
            if close_lots >= pos["qty"]:
                self._close_qty(pos, price, pos["qty"], "SL_Full", ts)
                return
            self._close_qty(pos, price, close_lots, "SL1", ts)
            pos["stage_sl"] = 2

        if pos["qty"] <= 0:
            return

        if self.tp_mode == "two_stage" and pos["stage_tp"] == 1 and _engine_target_hit(direction, pos["tp1"], price):
            close_lots = self._first_stage_lots(pos)
            if close_lots >= pos["qty"]:
                self._close_qty(pos, price, pos["qty"], "TP_Full", ts)
                return
            self._close_qty(pos, price, close_lots, "TP1", ts)
            pos["stage_tp"] = 2
            pos["stage_sl"] = 2
            pos["sl1"] = pos["entry_price"]
            pos["sl2"] = pos["entry_price"]
        elif self.tp_mode == "single" and _engine_target_hit(direction, pos["tp2"], price):
            self._close_qty(pos, price, pos["qty"], "TP_Full", ts)

    def _position_event_levels(self, pos: Dict[str, Any], start: float, end: float) -> List[float]:
        if pos["qty"] <= 0:
            return []
        is_up = end > start
        levels: List[float] = []
        if pos["direction"] == "LONG":
            if not is_up:
                levels.append(self._final_stop_price(pos))
                if self.sl_mode == "two_stage" and pos["stage_sl"] == 1:
                    levels.append(pos["sl1"])
            elif self.tp_mode == "two_stage" and pos["stage_tp"] == 1:
                levels.append(pos["tp1"])
            elif self.tp_mode == "single":
                levels.append(pos["tp2"])
        else:
            if is_up:
                levels.append(self._final_stop_price(pos))
                if self.sl_mode == "two_stage" and pos["stage_sl"] == 1:
                    levels.append(pos["sl1"])
            elif self.tp_mode == "two_stage" and pos["stage_tp"] == 1:
                levels.append(pos["tp1"])
            elif self.tp_mode == "single":
                levels.append(pos["tp2"])
        return levels

    @staticmethod
    def _is_between(level: float, start: float, end: float) -> bool:
        return start < level <= end if end > start else end <= level < start

    def _next_path_event(self, start: float, end: float) -> Optional[float]:
        if start == end:
            return None
        levels: List[float] = []
        for pos in self.positions:
            levels.extend(
                level
                for level in self._position_event_levels(pos, start, end)
                if self._is_between(level, start, end)
            )
        for order in self.pending_orders:
            limit = order["limit_p"]
            if self._is_between(limit, start, end):
                if (order["direction"] == "LONG" and end < start) or (
                    order["direction"] == "SHORT" and end > start
                ):
                    levels.append(limit)
        if not levels:
            return None
        return min(levels) if end > start else max(levels)

    def _fill_orders_at_price(self, price: float, ts: Any, is_open: bool) -> None:
        surviving: List[Dict[str, Any]] = []
        for order in self.pending_orders:
            limit = order["limit_p"]
            fillable = (
                (order["direction"] == "LONG" and price <= limit)
                or (order["direction"] == "SHORT" and price >= limit)
            ) if is_open else math.isclose(price, limit)
            if not fillable:
                surviving.append(order)
                continue

            fill_price = price if is_open else limit
            merge_target = order.get("merge_target")
            if merge_target is not None:
                if any(
                    merge_target is position and position["qty"] > 0 for position in self.positions
                ):
                    self._merge_addon_into_position(merge_target, fill_price, order)
                continue
            self.positions.append(self._make_position(order, fill_price, ts))
        self.pending_orders = surviving

    def _process_bar_path(self, opn: float, high: float, low: float, close: float, ts: Any) -> None:
        if self.intrabar_path == "reverse_ohlc":
            path = [opn, high, low, close] if close > opn else [opn, low, high, close]
        else:
            path = [opn, low, high, close] if close > opn else [opn, high, low, close]
        current = path[0]
        for pos in list(self.positions):
            self._trigger_position_at_price(pos, current, ts)
        self._remove_closed_positions()
        self._fill_orders_at_price(current, ts, is_open=True)

        for endpoint in path[1:]:
            while True:
                event_price = self._next_path_event(current, endpoint)
                if event_price is None:
                    current = endpoint
                    break
                current = event_price
                for pos in list(self.positions):
                    self._trigger_position_at_price(pos, current, ts)
                self._remove_closed_positions()
                self._fill_orders_at_price(current, ts, is_open=False)

    def _remove_closed_positions(self) -> None:
        self.positions = [pos for pos in self.positions if pos["qty"] > 0]
        self.pending_orders = [
            order
            for order in self.pending_orders
            if order.get("merge_target") is None
            or any(order["merge_target"] is position for position in self.positions)
        ]

    def _process_runner_and_reverse(
        self,
        close: float,
        ts: Any,
        is_1m_bearish: bool,
        is_1m_bullish: bool,
        is_bearish_entry: bool,
        is_bullish_entry: bool,
    ) -> None:
        for pos in list(self.positions):
            if pos["direction"] == "LONG":
                if pos["stage_tp"] == 2 and self.tp_mode == "two_stage" and is_1m_bearish:
                    self._close_qty(pos, close, pos["qty"], "Runner_Rev", ts)
                elif is_bearish_entry:
                    self._close_qty(pos, close, pos["qty"], "Reverse", ts)
            else:
                if pos["stage_tp"] == 2 and self.tp_mode == "two_stage" and is_1m_bullish:
                    self._close_qty(pos, close, pos["qty"], "Runner_Rev", ts)
                elif is_bullish_entry:
                    self._close_qty(pos, close, pos["qty"], "Reverse", ts)
        self._remove_closed_positions()
        if is_bearish_entry:
            self.pending_orders = [
                order for order in self.pending_orders if order["direction"] != "LONG"
            ]
        if is_bullish_entry:
            self.pending_orders = [
                order for order in self.pending_orders if order["direction"] != "SHORT"
            ]

    def _merge_addon_into_position(
        self, position: Dict[str, Any], fill_price: float, order: Dict[str, Any]
    ) -> None:
        old_lots = self._as_lots(position["qty"])
        add_lots = self._as_lots(order["qty"])
        total_lots = old_lots + add_lots
        position["entry_price"] = (
            position["entry_price"] * old_lots + fill_price * add_lots
        ) / total_lots
        position["qty"] = total_lots
        position["sl1"] = order["sl1"]
        position["sl2"] = order["sl2"]
        position["initial_sl"] = order["sl1"]
        position["tp1"] = order["tp1"]
        position["tp2"] = order["tp2"]
        position["stage_sl"] = 1
        position["stage_tp"] = 1
        position["signal_level"] = order["signal_level"]
        position["entry_type"] = order.get("entry_type", position.get("entry_type", "UNKNOWN"))
        position["addon_count"] = position.get("addon_count", 0) + 1

    def _create_order(
        self,
        direction: str,
        qty: int,
        entry_price: float,
        sl1: float,
        sl2: float,
        tp1: float,
        tp2: float,
        signal_level: int,
        ts: Any,
        addon_count: int = 0,
        entry_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        resolved_entry_type = (
            entry_type
            if entry_type is not None
            else {3: "CISD", 2: "MSS", 1: "Sweep"}.get(signal_level, "UNKNOWN")
        )
        return {
            "direction": direction,
            "qty": self._as_lots(qty),
            "limit_p": entry_price,
            "sl1": sl1,
            "sl2": sl2,
            "tp1": tp1,
            "tp2": tp2,
            "bars_pending": 0,
            "signal_level": signal_level,
            "entry_type": resolved_entry_type,
            "addon_count": addon_count,
            "entry_time": ts,
        }

    def _build_signal_order(
        self,
        direction: str,
        close: float,
        next_open: float,
        ref_close: float,
        index: int,
        b_ob_low: np.ndarray,
        b_ob_high: np.ndarray,
        leg_low_1m: np.ndarray,
        conf_sl_1m: np.ndarray,
        br_ob_high: np.ndarray,
        br_ob_low: np.ndarray,
        leg_high_1m: np.ndarray,
        conf_sh_1m: np.ndarray,
        signal_level: int,
        ts: Any,
    ) -> Dict[str, Any]:
        if direction == "LONG":
            ob_low, ob_high = b_ob_low[index], b_ob_high[index]
            entry = (
                next_open
                if self.entry_mode == "market"
                else (ob_high if not np.isnan(ob_high) else close)
            )
            levels = compute_sl_tp_levels(
                direction="LONG",
                entry_price=entry,
                ref_close=ref_close,
                ob_low=ob_low,
                ob_high=ob_high,
                confirmed_sl=conf_sl_1m[index],
                confirmed_sh=np.nan,
                leg_low=leg_low_1m[index],
                leg_high=np.nan,
                sl_mode=self.sl_mode,
                tp1_rr=self.tp1_rr,
                default_rr=self.default_rr,
                sl_scale_mode=self.sl_scale_mode,
                min_sl_points=self.min_sl_points,
                max_sl_points=self.max_sl_points,
                max_sl2_points=self.max_sl2_points,
                min_sl_pct=self.min_sl_pct,
                max_sl_pct=self.max_sl_pct,
            )
        else:
            ob_high, ob_low = br_ob_high[index], br_ob_low[index]
            entry = (
                next_open
                if self.entry_mode == "market"
                else (ob_low if not np.isnan(ob_low) else close)
            )
            levels = compute_sl_tp_levels(
                direction="SHORT",
                entry_price=entry,
                ref_close=ref_close,
                ob_low=ob_low,
                ob_high=ob_high,
                confirmed_sl=np.nan,
                confirmed_sh=conf_sh_1m[index],
                leg_low=np.nan,
                leg_high=leg_high_1m[index],
                sl_mode=self.sl_mode,
                tp1_rr=self.tp1_rr,
                default_rr=self.default_rr,
                sl_scale_mode=self.sl_scale_mode,
                min_sl_points=self.min_sl_points,
                max_sl_points=self.max_sl_points,
                max_sl2_points=self.max_sl2_points,
                min_sl_pct=self.min_sl_pct,
                max_sl_pct=self.max_sl_pct,
            )

        return self._create_order(
            direction,
            self.order_lots,
            entry,
            levels["sl1"],
            levels["sl2"],
            levels["tp1"],
            levels["tp2"],
            signal_level,
            ts,
        )

    def _apply_signal(self, order: Dict[str, Any], is_addon: bool) -> None:
        if not is_addon or self.addon_independent_legs:
            if self.entry_mode == "market":
                self.positions.append(
                    self._make_position(order, order["limit_p"], order["entry_time"])
                )
            else:
                self.pending_orders.append(order)
            return

        existing_position = self.positions[0] if self.positions else None
        existing_order = self.pending_orders[0] if self.pending_orders else None
        if existing_position is not None:
            order["qty"] = 1
            if self.entry_mode == "market":
                self._merge_addon_into_position(existing_position, order["limit_p"], order)
            else:
                order["merge_target"] = existing_position
                self.pending_orders.append(order)
            return

        assert existing_order is not None
        order["qty"] = self._as_lots(existing_order["qty"]) + 1
        order["addon_count"] = existing_order.get("addon_count", 0) + 1
        self.pending_orders = [order]

    def run(self, df_1m: pd.DataFrame) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
        self.reset()
        n = len(df_1m)
        if n == 0:
            return self.trades, df_1m

        close_arr = df_1m["close"].to_numpy()
        open_arr = df_1m["open"].to_numpy()
        high_arr = df_1m["high"].to_numpy()
        low_arr = df_1m["low"].to_numpy()
        ts_series = pd.to_datetime(df_1m["ts"])
        ts_arr = ts_series.to_numpy()
        sec_arr = (
            ts_series.dt.hour * 3600 + ts_series.dt.minute * 60 + ts_series.dt.second
        ).to_numpy()

        def bool_column(name: str) -> np.ndarray:
            return df_1m[name].fillna(False).to_numpy() if name in df_1m else np.zeros(n, dtype=bool)

        mss_bullish, mss_bearish = bool_column("mss_bullish"), bool_column("mss_bearish")
        cisd_bullish, cisd_bearish = bool_column("cisd_bullish"), bool_column("cisd_bearish")
        sweep_low, sweep_high = bool_column("sweep_low"), bool_column("sweep_high")
        trend_5m = df_1m["trend_5m"].to_numpy()
        is_volatile = (
            df_1m["is_volatile"].fillna(True).to_numpy()
            if "is_volatile" in df_1m
            else np.ones(n, dtype=bool)
        )

        def numeric_column(name: str) -> np.ndarray:
            return df_1m.get(name, pd.Series(np.nan, index=df_1m.index)).to_numpy()

        b_ob_low, b_ob_high = numeric_column("bullish_ob_low"), numeric_column("bullish_ob_high")
        leg_low, conf_sl = numeric_column("leg_low_1m"), numeric_column("confirmed_sl_1m")
        br_ob_high, br_ob_low = numeric_column("bearish_ob_high"), numeric_column("bearish_ob_low")
        leg_high, conf_sh = numeric_column("leg_high_1m"), numeric_column("confirmed_sh_1m")
        ref_close_arr = (
            df_1m["ref_close_ltf"].to_numpy()
            if "ref_close_ltf" in df_1m.columns
            else close_arr
        )

        for i in range(n):
            ts, bar_sec = ts_arr[i], sec_arr[i]
            for order in self.pending_orders:
                order["bars_pending"] += 1
            self.pending_orders = [
                order
                for order in self.pending_orders
                if order["bars_pending"] <= self.max_pending_bars
            ]

            if self.isq_mode and self.isq_start_sec <= bar_sec <= self.isq_end_sec:
                self.pending_orders.clear()
                for pos in list(self.positions):
                    self._close_qty(pos, close_arr[i], pos["qty"], "ISQ", ts)
                self.positions.clear()
                continue

            self._process_bar_path(open_arr[i], high_arr[i], low_arr[i], close_arr[i], ts)

            cb_i, cr_i = cisd_bullish[i], cisd_bearish[i]
            mb_i, mr_i = mss_bullish[i], mss_bearish[i]
            sl_i, sh_i = sweep_low[i], sweep_high[i]
            is_bull_any_i, is_bear_any_i = runner_reverse_flags(cb_i, cr_i, mb_i, mr_i, sl_i, sh_i)
            direction, signal_level = aligned_entry_signal(
                trend_5m[i], cb_i, cr_i, mb_i, mr_i, sl_i, sh_i
            )
            self._process_runner_and_reverse(
                close_arr[i],
                ts,
                is_bear_any_i,
                is_bull_any_i,
                direction == "SHORT",
                direction == "LONG",
            )

            if i == n - 1 or direction is None:
                continue
            if (
                entry_block_reason(
                    self.rule_cfg,
                    int(bar_sec),
                    False,
                    bool(is_volatile[i]),
                    signal_level,
                )
                is not None
            ):
                continue

            is_addon = False
            if not self.positions and not self.pending_orders:
                can_enter = True
            elif self.add_on_mode and len(self.positions) + len(self.pending_orders) == 1:
                existing = self.positions[0] if self.positions else self.pending_orders[0]
                can_enter = (
                    existing["direction"] == direction
                    and existing["signal_level"] == 1
                    and signal_level >= 2
                    and existing.get("addon_count", 0) == 0
                    and self._as_lots(existing["qty"]) + 1 <= self.max_position_lots
                )
                is_addon = can_enter
            else:
                can_enter = False
            if not can_enter:
                continue

            ref_c = ref_close_arr[i] if not np.isnan(ref_close_arr[i]) else close_arr[i]
            order = self._build_signal_order(
                direction,
                close_arr[i],
                open_arr[i + 1],
                ref_c,
                i,
                b_ob_low,
                b_ob_high,
                leg_low,
                conf_sl,
                br_ob_high,
                br_ob_low,
                leg_high,
                conf_sh,
                signal_level,
                ts,
            )
            if is_addon:
                order["qty"] = 1
                if not self.addon_independent_legs and self.positions:
                    pos0 = self.positions[0]
                    old_lots = self._as_lots(pos0["qty"])
                    projected_entry = (pos0["entry_price"] * old_lots + order["limit_p"]) / (
                        old_lots + 1
                    )
                    projected_sl_dist = (
                        (projected_entry - order["sl1"])
                        if direction == "LONG"
                        else (order["sl1"] - projected_entry)
                    )
                    max_allowed = (
                        ref_c * self.max_sl_pct
                        if self.sl_scale_mode == "pct"
                        else self.max_sl_points
                    )
                    if projected_sl_dist > max_allowed:
                        continue
            self._apply_signal(order, is_addon)

        self.pending_orders.clear()
        last_ts, last_close = ts_arr[-1], close_arr[-1]
        for pos in list(self.positions):
            self._close_qty(pos, last_close, pos["qty"], "EOD", last_ts)
        self.positions.clear()
        return self.trades, df_1m
