from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from smc_trader.backtester import Backtester
from smc_trader.config import (
    COMMISSION_FEE,
    DEFAULT_PRESET,
    FUTURES_POINT_VALUE,
    SLIPPAGE_POINTS,
    get_preset_config,
)
from smc_trader.data_provider import resample_timeframe
from smc_trader.smc_detector import SMCDetector


class StatsValidator:
    """多週期 SMC 策略高階統計檢定與驗證模組（支援 30M/5M WFA、母倉位 MCPT 與 Bootstrap CI）。"""

    def __init__(
        self,
        default_alpha: float = 0.05,
        point_value: float = FUTURES_POINT_VALUE,
        slippage: float = SLIPPAGE_POINTS,
        commission: float = COMMISSION_FEE,
    ):
        self.default_alpha = default_alpha
        self.point_value = point_value
        self.slippage = slippage
        self.commission = commission

    @staticmethod
    def _group_trades_by_position(trades: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        has_valid_pos_id = any((t.get("position_id") or 0) >= 1 for t in trades)
        if not has_valid_pos_id:
            return [[t] for t in trades]

        groups: Dict[Any, List[Dict[str, Any]]] = {}
        ungrouped: List[List[Dict[str, Any]]] = []
        for t in trades:
            pid = t.get("position_id") or 0
            if pid >= 1:
                groups.setdefault(pid, []).append(t)
            else:
                ungrouped.append([t])
        return list(groups.values()) + ungrouped

    def run_bootstrap_ci(self, trades: List[Dict[str, Any]], num_bootstrap: int = 2000) -> Dict[str, Any]:
        if not trades:
            return {
                "low_ci": 0.0,
                "high_ci": 0.0,
                "mean_pnl": 0.0,
                "passed": False,
                "distribution": [],
            }

        groups = self._group_trades_by_position(trades)
        pnls = np.array([sum(t["pnl"] for t in g) for g in groups], dtype=float)
        n = len(pnls)

        rng = np.random.default_rng(42)
        bootstrap_indices = rng.choice(n, size=(num_bootstrap, n), replace=True)
        bootstrap_samples = pnls[bootstrap_indices]
        bootstrap_means = np.mean(bootstrap_samples, axis=1)

        low_ci = np.percentile(bootstrap_means, 2.5)
        high_ci = np.percentile(bootstrap_means, 97.5)
        mean_pnl = np.mean(pnls)
        passed = low_ci > 0.0

        return {
            "low_ci": round(float(low_ci), 1),
            "high_ci": round(float(high_ci), 1),
            "mean_pnl": round(float(mean_pnl), 1),
            "passed": bool(passed),
            "distribution": bootstrap_means.tolist(),
        }

    def run_block_bootstrap_ci(
        self,
        trades: List[Dict[str, Any]],
        block_size: int = 10,
        num_bootstrap: int = 2000,
    ) -> Dict[str, Any]:
        """以區塊拔靴法 (Circular Block Bootstrap) 估計母倉位平均淨損益之 95% 信賴區間。"""
        if not trades:
            return {
                "low_ci": 0.0,
                "high_ci": 0.0,
                "mean_pnl": 0.0,
                "block_size": int(block_size),
                "passed": False,
            }

        groups = self._group_trades_by_position(trades)
        pnls = np.array([sum(t["pnl"] for t in g) for g in groups], dtype=float)
        n = len(pnls)
        b = max(1, min(int(block_size), n))

        rng = np.random.default_rng(42)
        num_blocks = int(np.ceil(n / b))
        starts = rng.integers(0, n, size=(num_bootstrap, num_blocks))
        idx = (starts[:, :, None] + np.arange(b)[None, None, :]) % n
        samples = idx.reshape(num_bootstrap, num_blocks * b)[:, :n]
        means = pnls[samples].mean(axis=1)

        low_ci = float(np.percentile(means, 2.5))
        high_ci = float(np.percentile(means, 97.5))
        return {
            "low_ci": round(low_ci, 1),
            "high_ci": round(high_ci, 1),
            "mean_pnl": round(float(np.mean(pnls)), 1),
            "block_size": b,
            "passed": bool(low_ci > 0.0),
        }

    def run_mcpt(self, trades: List[Dict[str, Any]], num_permutations: int = 1000) -> Dict[str, Any]:
        """母倉位淨利符號置換檢定 (H0: E[Net PnL] <= 0)，含 Phipson-Smyth 有限樣本修正。"""
        null_desc = "E[Net PnL] <= 0 (parent-position sign-flip)"
        if not trades:
            return {
                "p_value": 1.0,
                "p_value_two_sided": 1.0,
                "p_value_gross": 1.0,
                "t_stat_net": 0.0,
                "real_profit": 0.0,
                "passed": False,
                "distribution": [],
                "null_hypothesis": null_desc,
            }

        groups = self._group_trades_by_position(trades)
        net_arr = np.array([sum(t["pnl"] for t in grp) for grp in groups], dtype=float)
        gross_arr = np.array(
            [
                sum(
                    t["gross_points"] * t.get("point_value", self.point_value) * t["qty"]
                    if "gross_points" in t
                    else t["pnl"]
                    for t in grp
                )
                for grp in groups
            ],
            dtype=float,
        )

        real_profit = float(np.sum(net_arr))
        real_gross = float(np.sum(gross_arr))
        n_groups = len(groups)

        rng = np.random.default_rng(42)
        random_dirs = rng.choice([-1, 1], size=(num_permutations, n_groups))
        random_profits = random_dirs @ net_arr
        random_gross = random_dirs @ gross_arr

        p_value = (int(np.sum(random_profits >= real_profit)) + 1) / (num_permutations + 1)
        p_value_two_sided = (int(np.sum(np.abs(random_profits) >= abs(real_profit))) + 1) / (
            num_permutations + 1
        )
        p_value_gross = (int(np.sum(random_gross >= real_gross)) + 1) / (num_permutations + 1)

        if n_groups >= 2:
            std_net = float(np.std(net_arr, ddof=1))
            t_stat_net = float(np.mean(net_arr) / (std_net / np.sqrt(n_groups))) if std_net > 0 else 0.0
        else:
            t_stat_net = 0.0

        passed = bool(real_profit > 0.0 and p_value < self.default_alpha)

        return {
            "p_value": round(float(p_value), 4),
            "p_value_two_sided": round(float(p_value_two_sided), 4),
            "p_value_gross": round(float(p_value_gross), 4),
            "t_stat_net": round(t_stat_net, 4),
            "real_profit": round(float(real_profit), 1),
            "passed": passed,
            "distribution": random_profits.tolist(),
            "null_hypothesis": null_desc,
        }

    def run_bonferroni(self, p_value: float, num_tests: int = 64) -> Dict[str, Any]:
        adjusted_alpha = self.default_alpha / num_tests
        passed = p_value < adjusted_alpha
        return {
            "original_alpha": self.default_alpha,
            "adjusted_alpha": round(adjusted_alpha, 4),
            "p_value": p_value,
            "num_tests": num_tests,
            "passed": bool(passed),
        }

    def run_walk_forward(
        self,
        df_1m: pd.DataFrame,
        df_5m: Optional[pd.DataFrame] = None,
        num_folds: int = 3,
        train_ratio: float = 0.7,
        backtester_kwargs: Optional[Dict[str, Any]] = None,
        tp1_candidates: Optional[List[float]] = None,
        rr_candidates: Optional[List[float]] = None,
        detector_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """支援任意多週期（預設 30M/5M）的真實 Backtester Walk-Forward 驗證。"""
        if df_1m is None or len(df_1m) == 0:
            return {"avg_is_profit": 0.0, "avg_oos_profit": 0.0, "wfe": 0.0, "passed": False, "folds": []}

        df_1m_sorted = df_1m.copy()
        df_1m_sorted["ts"] = pd.to_datetime(df_1m_sorted["ts"])
        df_1m_sorted = df_1m_sorted.sort_values("ts").reset_index(drop=True)

        n = len(df_1m_sorted)
        fold_size = int(n / (num_folds + 1))
        if fold_size <= 0:
            return {"avg_is_profit": 0.0, "avg_oos_profit": 0.0, "wfe": 0.0, "passed": False, "folds": []}

        preset_name = (backtester_kwargs or {}).get("preset", DEFAULT_PRESET)
        pcfg = get_preset_config(preset_name)
        htf_min = int((detector_kwargs or {}).get("htf_minutes", pcfg["htf_minutes"]))
        ltf_min = int((detector_kwargs or {}).get("ltf_minutes", pcfg["ltf_minutes"]))
        skip_sess_end = bool((detector_kwargs or {}).get("skip_session_end", pcfg["skip_session_end"]))

        det_kw = {
            "swing_window_htf": pcfg["swing_window_htf"],
            "swing_window_ltf": pcfg["swing_window_ltf"],
            "htf_minutes": htf_min,
            "ltf_minutes": ltf_min,
            "volume_ma_period": pcfg["volume_ma_period"],
            "volume_mult": pcfg["volume_mult"],
            "atr_period": pcfg["atr_period"],
            "atr_ma_period": pcfg["atr_ma_period"],
            "atr_mult": pcfg["atr_mult"],
            "htf_buffer_scale_mode": pcfg["htf_buffer_scale_mode"],
            "pullback_buffer_atr_mult": pcfg["htf_buffer_atr_mult"],
            "htf_buffer_min_pct": pcfg["htf_buffer_min_pct"],
            "htf_buffer_max_pct": pcfg["htf_buffer_max_pct"],
            "pullback_buffer_min": pcfg["htf_buffer_min_pts"],
            "pullback_buffer_max": pcfg["htf_buffer_max_pts"],
            "cisd_time_filter": pcfg["cisd_time_filter"],
        }
        if detector_kwargs:
            for k, v in detector_kwargs.items():
                if k != "skip_session_end":
                    det_kw[k] = v
        detector = SMCDetector(**det_kw)

        base_bt_kw: Dict[str, Any] = {
            "preset": preset_name,
            "point_value": self.point_value,
            "slippage": self.slippage,
            "commission": self.commission,
        }
        if backtester_kwargs:
            base_bt_kw.update(backtester_kwargs)

        eff_tp_mode = base_bt_kw.get("tp_mode") or pcfg["tp_mode"]
        if eff_tp_mode == "single":
            tp1_grid = [tp1_candidates[0]] if tp1_candidates else [base_bt_kw.get("tp1_rr", pcfg["tp1_rr"])]
            rr_grid = rr_candidates if rr_candidates is not None else [2.5, 3.0, 3.5]
        else:
            tp1_grid = tp1_candidates if tp1_candidates is not None else [1.5, 2.0, 2.5]
            rr_grid = rr_candidates if rr_candidates is not None else [3.5, 4.8, 5.5]

        def _prepare_1m_exec(slice_1m: pd.DataFrame) -> pd.DataFrame:
            df_h = resample_timeframe(slice_1m, htf_min, include_last_1m_ts=True)
            df_l = resample_timeframe(slice_1m, ltf_min, include_last_1m_ts=True)
            if df_h.empty or df_l.empty:
                return pd.DataFrame()
            df_h_p = detector.process_htf_structure(df_h, htf_minutes=htf_min)
            df_l_p = detector.process_ltf_signals(df_l, df_h_p, htf_minutes=htf_min, ltf_minutes=ltf_min)
            return detector.build_1m_execution_frame(slice_1m, df_l_p, ltf_minutes=ltf_min, skip_session_end=skip_sess_end)

        is_profits: List[float] = []
        oos_profits: List[float] = []
        folds: List[Dict[str, Any]] = []

        for fold in range(num_folds):
            start_idx = fold * fold_size
            train_end_idx = start_idx + int(fold_size * 2 * train_ratio)
            test_end_idx = start_idx + fold_size * 2
            if test_end_idx > n or train_end_idx <= start_idx or test_end_idx <= train_end_idx:
                break

            df_train_1m = df_1m_sorted.iloc[start_idx:train_end_idx].reset_index(drop=True)
            df_test_1m = df_1m_sorted.iloc[train_end_idx:test_end_idx].reset_index(drop=True)

            df_train_proc = _prepare_1m_exec(df_train_1m)
            df_test_proc = _prepare_1m_exec(df_test_1m)
            if df_train_proc.empty or df_test_proc.empty:
                continue

            best_tp1 = base_bt_kw.get("tp1_rr") or pcfg["tp1_rr"]
            best_rr = base_bt_kw.get("default_rr") or pcfg["default_rr"]
            best_is_profit = -float("inf")
            best_is_trades = 0

            for tp1_val in tp1_grid:
                for rr_val in rr_grid:
                    bt_is = Backtester(**{**base_bt_kw, "tp1_rr": tp1_val, "default_rr": rr_val})
                    tr_is, _ = bt_is.run(df_train_proc)
                    pnl_is = bt_is.balance - bt_is.initial_capital
                    if pnl_is > best_is_profit:
                        best_is_profit = pnl_is
                        best_tp1 = tp1_val
                        best_rr = rr_val
                        best_is_trades = len(tr_is)

            bt_oos = Backtester(**{**base_bt_kw, "tp1_rr": best_tp1, "default_rr": best_rr})
            tr_oos, _ = bt_oos.run(df_test_proc)
            oos_profit = bt_oos.balance - bt_oos.initial_capital

            is_profits.append(best_is_profit)
            oos_profits.append(oos_profit)
            folds.append({
                "fold": fold + 1,
                "is_start": str(df_train_1m["ts"].min()),
                "is_end": str(df_train_1m["ts"].max()),
                "oos_start": str(df_test_1m["ts"].min()),
                "oos_end": str(df_test_1m["ts"].max()),
                "best_tp1_rr": best_tp1,
                "best_rr": best_rr,
                "is_profit": round(float(best_is_profit), 1),
                "oos_profit": round(float(oos_profit), 1),
                "is_trades": best_is_trades,
                "oos_trades": len(tr_oos),
            })

        avg_is = float(np.mean(is_profits)) if is_profits else 0.0
        avg_oos = float(np.mean(oos_profits)) if oos_profits else 0.0
        wfe = (avg_oos / avg_is) * 100.0 if avg_is > 0 else (100.0 if avg_oos > 0 else 0.0)
        passed = bool(folds) and wfe >= 50.0 and avg_oos > 0.0

        return {
            "avg_is_profit": round(avg_is, 1),
            "avg_oos_profit": round(avg_oos, 1),
            "wfe": round(wfe, 2),
            "passed": bool(passed),
            "folds": folds,
        }
