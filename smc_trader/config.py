import copy
import os
from pathlib import Path
from typing import Any, Dict
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- Shioaji API 設定 ---
SHIOAJI_API_KEY = os.getenv("SHIOAJI_API_KEY") or os.getenv("API_KEY", "")
SHIOAJI_SECRET_KEY = os.getenv("SHIOAJI_SECRET_KEY") or os.getenv("SECRET_KEY", "")
SHIOAJI_SIMULATION = os.getenv("SHIOAJI_SIMULATION", "true").lower() == "true"

# --- 交易商品與點值設定 ---
TARGET_SYMBOL = "MXF"
CONTRACT_CODE = os.getenv("SMC_CONTRACT_CODE", "MXFR1")  # 預設小台 MXFR1；微台可設 TMFR1
BIG_TX_POINT_VALUE = 200.0     # 大台 TX 每點價值（嚴禁實盤下單退回大台）
MINI_TX_POINT_VALUE = 50.0     # 小台 MXF / MTX 每點價值
MICRO_TX_POINT_VALUE = 10.0    # 微台 TMF 每點價值
FUTURES_POINT_VALUE = MINI_TX_POINT_VALUE

# --- 交易摩擦與安全防護常數 ---
INITIAL_CAPITAL = 1000000.0
SLIPPAGE_POINTS = 2.0          # 單邊滑價點數（來回共 4 點）
COMMISSION_FEE = 20.0          # 單邊手續費 NTD（小台來回共 40 元）
MICRO_COMMISSION_FEE = 10.0    # 微台單邊手續費預估 NTD
FUTURES_TAX_RATE = 0.00002     # 期貨交易稅率（單邊十萬分之二）
MAX_GAP_FILTER_POINTS = 400.0  # 市價委託極端跳空防護門檻

# --- SMC 偵測基礎常數 ---
HTF_MINUTES = 30
LTF_MINUTES = 5
SWING_WINDOW_HTF = 5
SWING_WINDOW_LTF = 3
SWING_WINDOW_5M = SWING_WINDOW_HTF  # 向後相容別名
SWING_WINDOW_1M = SWING_WINDOW_LTF  # 向後相容別名
VOLUME_MA_PERIOD = 20
VOLUME_MULT = 1.3
ATR_PERIOD = 14
ATR_MA_PERIOD = 20
ATR_MULT = 0.9

# --- 無量綱百分比風險參數（跨 22k ~ 50k 指數自動縮放） ---
SL_SCALE_MODE = "pct"          # "pct" (依價格百分比) 或 "points" (固定點數)
MIN_SL_PCT = 0.0015            # 最小止損距離：0.15% × 價格（22k≈33點, 47k≈70.5點）
MAX_SL_PCT = 0.0080            # 最大止損距離：0.80% × 價格（22k≈176點, 47k≈376點）
MIN_SL_POINTS = 30.0           # 絕對最小止損點數保底
MAX_SL_POINTS = 999.0          # 百分比模式下之絕對硬上限（points 模式預設可改 180.0）

HTF_BUFFER_SCALE_MODE = "pct"  # "pct" 或 "points"
HTF_BUFFER_ATR_MULT = 1.0
HTF_BUFFER_MIN_PCT = 0.0004    # 0.04% × 價格
HTF_BUFFER_MAX_PCT = 0.0050    # 0.50% × 價格
HTF_BUFFER_MIN_PTS = 10.0
HTF_BUFFER_MAX_PTS = 120.0

# --- 預設交易行為常數（對應預設 Preset: cand1） ---
DEFAULT_PRESET = os.getenv("SMC_PRESET", "cand1").strip().lower()
TP1_RR = 2.0
DEFAULT_RR = 3.0
MAX_PENDING_BARS = 20
DEFAULT_ORDER_LOTS = 2
MAX_POSITION_LOTS = 3
MIN_SIGNAL_LEVEL = 1
DEFAULT_TIME_FILTER = False
CISD_TIME_FILTER = False
SKIP_SESSION_END = True
DEFAULT_ENTRY_MODE = "market"
DEFAULT_SL_MODE = "two_stage"
DEFAULT_TP_MODE = "single"
DEFAULT_ISQ_MODE = False
DEFAULT_ADD_ON_MODE = False

ENTRY_WINDOW_START = "09:00"
ENTRY_WINDOW_END = "11:00"
INTRADAY_EXIT_START = "13:30"
INTRADAY_EXIT_END = "13:45"

# --- 雙候選策略組態中心 (Single Source of Truth) ---
_BASE_MTF_24H_MARKET: Dict[str, Any] = {
    "htf_minutes": 30,
    "ltf_minutes": 5,
    "swing_window_htf": 5,
    "swing_window_ltf": 3,
    "volume_ma_period": VOLUME_MA_PERIOD,
    "volume_mult": VOLUME_MULT,
    "atr_period": ATR_PERIOD,
    "atr_ma_period": ATR_MA_PERIOD,
    "atr_mult": ATR_MULT,
    "htf_buffer_scale_mode": "pct",
    "htf_buffer_atr_mult": 1.0,
    "htf_buffer_min_pct": 0.0004,
    "htf_buffer_max_pct": 0.0050,
    "htf_buffer_min_pts": 10.0,
    "htf_buffer_max_pts": 120.0,
    "cisd_time_filter": False,
    "skip_session_end": True,
    "time_filter": False,
    "entry_mode": "market",
    "min_signal_level": 1,
    "sl_mode": "two_stage",
    "sl_scale_mode": "pct",
    "min_sl_pct": 0.0015,
    "max_sl_pct": 0.0080,
    "min_sl_points": 30.0,
    "max_sl_points": 999.0,
    "max_pending_bars": 20,
    "order_lots": 2,
    "max_position_lots": 3,
    "isq_mode": False,
    "add_on_mode": False,
}

STRATEGY_PRESETS: Dict[str, Dict[str, Any]] = {
    "cand0": {
        "preset_name": "cand0",
        "label": "候選 0 (舊版早盤)：5M/1M 09:00-11:00 限價（2★+、固定 110 點止損、單段 3.0R）",
        "htf_minutes": 5,
        "ltf_minutes": 1,
        "swing_window_htf": 5,
        "swing_window_ltf": 3,
        "volume_ma_period": VOLUME_MA_PERIOD,
        "volume_mult": VOLUME_MULT,
        "atr_period": ATR_PERIOD,
        "atr_ma_period": ATR_MA_PERIOD,
        "atr_mult": ATR_MULT,
        "htf_buffer_scale_mode": "points",
        "htf_buffer_atr_mult": 1.0,
        "htf_buffer_min_pct": 0.0004,
        "htf_buffer_max_pct": 0.0050,
        "htf_buffer_min_pts": 10.0,
        "htf_buffer_max_pts": 40.0,
        "cisd_time_filter": True,
        "skip_session_end": False,
        "time_filter": True,
        "entry_mode": "limit",
        "min_signal_level": 2,
        "sl_mode": "two_stage",
        "sl_scale_mode": "points",
        "min_sl_pct": 0.0015,
        "max_sl_pct": 0.0080,
        "min_sl_points": 20.0,
        "max_sl_points": 110.0,
        "max_pending_bars": 20,
        "order_lots": 2,
        "max_position_lots": 3,
        "isq_mode": False,
        "add_on_mode": False,
        "tp_mode": "single",
        "tp1_rr": 2.0,
        "default_rr": 3.0,
    },
    "cand1": {
        **_BASE_MTF_24H_MARKET,
        "preset_name": "cand1",
        "label": "候選 1：30M/5M 全天市價 單段 3.0R（零路徑誤差）",
        "tp_mode": "single",
        "tp1_rr": 2.0,
        "default_rr": 3.0,
    },
    "cand2": {
        **_BASE_MTF_24H_MARKET,
        "preset_name": "cand2",
        "label": "候選 2：30M/5M 全天市價 兩段 2.0R/4.8R（多空日夜均衡＋低回撤）",
        "tp_mode": "two_stage",
        "tp1_rr": 2.0,
        "default_rr": 4.8,
    },
}

PRESET_ALIASES: Dict[str, str] = {
    "cand0": "cand0",
    "0": "cand0",
    "cand_9": "cand0",
    "intraday_5m1m": "cand0",
    "cand1": "cand1",
    "1": "cand1",
    "single_3r": "cand1",
    "cand2": "cand2",
    "2": "cand2",
    "two_stage_48r": "cand2",
}


def normalize_preset_name(preset: str) -> str:
    key = (preset or DEFAULT_PRESET).strip().lower()
    if key not in PRESET_ALIASES:
        valid = ", ".join(sorted(STRATEGY_PRESETS.keys()))
        raise ValueError(
            f"未知的策略 preset {preset!r}，可用選項：{valid}（或別名 intraday_5m1m / single_3r / two_stage_48r）"
        )
    return PRESET_ALIASES[key]


def resolve_point_value_for_contract(contract_code: str) -> float:
    code = (contract_code or CONTRACT_CODE).strip().upper()
    if code.startswith("TXF"):
        raise ValueError(f"禁止使用大台合約 {contract_code!r}，僅允許小台 (MXF/MTX) 或微台 (TMF)")
    if code.startswith("TMF"):
        return MICRO_TX_POINT_VALUE
    return MINI_TX_POINT_VALUE


def resolve_commission_for_contract(contract_code: str) -> float:
    """依合約代碼回傳單邊預估手續費（微台 TMF 使用 MICRO_COMMISSION_FEE，小台 MXF 使用 COMMISSION_FEE）。"""
    code = (contract_code or CONTRACT_CODE).strip().upper()
    if code.startswith("TMF"):
        return MICRO_COMMISSION_FEE
    return COMMISSION_FEE


def get_preset_config(preset: str = DEFAULT_PRESET, **overrides: Any) -> Dict[str, Any]:
    """取得指定 preset 的完整參數複本，並套用非 None 的覆寫值。"""
    canonical = normalize_preset_name(preset)
    cfg = copy.deepcopy(STRATEGY_PRESETS[canonical])
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if int(cfg["min_signal_level"]) < 1:
        raise ValueError(f"min_signal_level 必須 >= 1，收到 {cfg['min_signal_level']!r}")
    if int(cfg["order_lots"]) < 1:
        raise ValueError(f"order_lots 必須 >= 1，收到 {cfg['order_lots']!r}")
    if int(cfg["htf_minutes"]) <= int(cfg["ltf_minutes"]):
        raise ValueError(
            f"htf_minutes ({cfg['htf_minutes']}) 必須大於 ltf_minutes ({cfg['ltf_minutes']})"
        )
    return cfg


# --- Telegram 設定 ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "-1004375180786")
TELEGRAM_SIGNAL_CHAT_ID = os.getenv("TELEGRAM_SIGNAL_CHAT_ID", "-1004375180786")
TELEGRAM_SETTLEMENT_CHAT_ID = os.getenv("TELEGRAM_SETTLEMENT_CHAT_ID", "-1004387856503")

# --- 資料庫/快取設定 ---
DATA_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_cache")
os.makedirs(DATA_CACHE_DIR, exist_ok=True)
