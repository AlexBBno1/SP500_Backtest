"""
Mean Reversion with Trend Filter

Core idea:
- Only mean-revert in an uptrend (avoid catching falling knives)
- Entry via RSI oversold OR Bollinger lower-band touch
- Exit via midline / RSI50 / time-based
- Optional ATR stop

No lookahead:
- Use prior-bar indicator values for decision at bar T.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Literal

import numpy as np
import pandas as pd

from .base import BaseStrategy, validate_data


ExitType = Literal["midline", "rsi50", "time"]


@dataclass
class _State:
    in_pos: bool = False
    entry_date: Optional[pd.Timestamp] = None
    entry_price: float = 0.0
    atr_at_entry: float = 0.0


class MeanReversionTrendFilterStrategy(BaseStrategy):
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        default = self.get_default_params()
        if params:
            default.update(params)
        super().__init__(default)

    def get_default_params(self) -> Dict[str, Any]:
        return {
            "trend_filter_ma": 200,
            "rsi_len": 2,
            "rsi_buy": 20,
            "bb_len": 20,
            "bb_k": 2.0,
            "meanrev_exit": "midline",  # midline | rsi50 | time
            "time_exit_days": 5,
            "stop_atr_len": 14,
            "k_stop": 1.5,
        }

    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "trend_filter_ma": [100, 150, 200],
            "rsi_len": [2, 5, 14],
            "rsi_buy": [10, 20, 30],
            "bb_len": [20, 50],
            "bb_k": [1.5, 2.0, 2.5],
            "meanrev_exit": ["midline", "rsi50", "time"],
            "time_exit_days": [2, 5, 10, 20],
            "stop_atr_len": [14, 20],
            "k_stop": [1.0, 1.5, 2.0],
        }

    def get_required_columns(self) -> List[str]:
        return ["open", "high", "low", "close"]

    def validate_params(self):
        p = self.params
        if int(p["trend_filter_ma"]) <= 1:
            raise ValueError("trend_filter_ma must be > 1")
        if int(p["rsi_len"]) <= 1:
            raise ValueError("rsi_len must be > 1")
        rb = float(p["rsi_buy"])
        if not (0 < rb < 50):
            raise ValueError("rsi_buy must be in (0,50)")
        if int(p["bb_len"]) <= 1:
            raise ValueError("bb_len must be > 1")
        if float(p["bb_k"]) <= 0:
            raise ValueError("bb_k must be > 0")
        if p["meanrev_exit"] not in ("midline", "rsi50", "time"):
            raise ValueError("meanrev_exit must be midline, rsi50, or time")
        if int(p["stop_atr_len"]) <= 1:
            raise ValueError("stop_atr_len must be > 1")
        if float(p["k_stop"]) <= 0:
            raise ValueError("k_stop must be > 0")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        validate_data(data, self.get_required_columns())
        p = self.params

        close = data["close"].astype(float)
        high = data["high"].astype(float)
        low = data["low"].astype(float)

        trend_len = int(p["trend_filter_ma"])
        rsi_len = int(p["rsi_len"])
        rsi_buy = float(p["rsi_buy"])
        bb_len = int(p["bb_len"])
        bb_k = float(p["bb_k"])
        exit_type: ExitType = p["meanrev_exit"]
        time_exit_days = int(p["time_exit_days"])
        atr_len = int(p["stop_atr_len"])
        k_stop = float(p["k_stop"])

        ma = close.rolling(trend_len).mean()
        prev_ma = ma.shift(1)

        rsi = self._rsi(close, rsi_len)
        prev_rsi = rsi.shift(1)

        mid = close.rolling(bb_len).mean()
        std = close.rolling(bb_len).std()
        lower = mid - bb_k * std
        prev_lower = lower.shift(1)
        prev_mid = mid.shift(1)

        atr = self._atr(data, atr_len)
        prev_atr = atr.shift(1)

        warmup = int(max(trend_len, bb_len, rsi_len, atr_len) + 3)
        sig = pd.Series(0.0, index=data.index, dtype=float)
        st = _State()

        self._indicators = pd.DataFrame(
            {
                "close": close,
                "trend_ma": ma,
                "rsi": rsi,
                "bb_mid": mid,
                "bb_lower": lower,
                "atr": atr,
            },
            index=data.index,
        )

        for i in range(warmup, len(data)):
            dt = data.index[i]
            c = float(close.iloc[i])
            l = float(low.iloc[i])
            a_entry = float(prev_atr.iloc[i]) if pd.notna(prev_atr.iloc[i]) else float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0

            trend_ok = pd.notna(prev_ma.iloc[i]) and c > float(prev_ma.iloc[i])

            if st.in_pos:
                exit_now = False

                # ATR stop
                if st.atr_at_entry > 0:
                    stop = st.entry_price - k_stop * st.atr_at_entry
                    if l <= stop:
                        exit_now = True

                if not exit_now:
                    if exit_type == "midline":
                        if pd.notna(prev_mid.iloc[i]) and c >= float(prev_mid.iloc[i]):
                            exit_now = True
                    elif exit_type == "rsi50":
                        if pd.notna(prev_rsi.iloc[i]) and float(prev_rsi.iloc[i]) >= 50.0:
                            exit_now = True
                    else:  # time
                        if st.entry_date is not None and (dt - st.entry_date).days >= time_exit_days:
                            exit_now = True

                if exit_now:
                    st = _State()
                    sig.iloc[i] = 0.0
                else:
                    sig.iloc[i] = 1.0
                continue

            # Flat: only long entries in uptrend
            if not trend_ok:
                sig.iloc[i] = 0.0
                continue

            rsi_entry = pd.notna(prev_rsi.iloc[i]) and float(prev_rsi.iloc[i]) <= rsi_buy
            bb_entry = pd.notna(prev_lower.iloc[i]) and c <= float(prev_lower.iloc[i])
            if rsi_entry or bb_entry:
                st.in_pos = True
                st.entry_date = dt
                st.entry_price = c
                st.atr_at_entry = a_entry
                sig.iloc[i] = 1.0
            else:
                sig.iloc[i] = 0.0

        self._signals = sig
        return sig

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        up = delta.clip(lower=0.0)
        down = (-delta).clip(lower=0.0)
        roll_up = up.ewm(alpha=1 / float(period), adjust=False, min_periods=period).mean()
        roll_down = down.ewm(alpha=1 / float(period), adjust=False, min_periods=period).mean()
        rs = roll_up / roll_down.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.fillna(50.0)

    @staticmethod
    def _atr(data: pd.DataFrame, period: int) -> pd.Series:
        high = data["high"].astype(float)
        low = data["low"].astype(float)
        close = data["close"].astype(float)
        prev_close = close.shift(1)
        tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / float(period), min_periods=period, adjust=False).mean()
        return atr


