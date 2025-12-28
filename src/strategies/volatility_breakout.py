"""
Volatility Breakout (Turtle / NRx / Bollinger Squeeze) with ATR stops.

Common behavior:
- Look for consolidation (volatility contraction), then trade breakout.
- Supports long/short.
- Uses ATR initial stop + trailing stop.
- Optional cooldown after exits.

No lookahead:
- Squeeze/range indicators are shifted by 1 bar for signal decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Literal

import numpy as np
import pandas as pd

from .base import BaseStrategy, validate_data


EntryType = Literal["donchian", "nrx", "bb_squeeze"]


@dataclass
class _State:
    pos_dir: int = 0
    entry_price: float = 0.0
    atr_at_entry: float = 0.0
    high_since: float = -np.inf
    low_since: float = np.inf
    cooldown_until: Optional[pd.Timestamp] = None


class VolatilityBreakoutStrategy(BaseStrategy):
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        default = self.get_default_params()
        if params:
            default.update(params)
        super().__init__(default)

    def get_default_params(self) -> Dict[str, Any]:
        return {
            "entry_type": "donchian",
            "entry_breakout_N": 50,
            "squeeze_window": 20,
            "squeeze_quantile": 0.2,
            "atr_len": 14,
            "k_stop": 2.0,
            "k_trail": 3.0,
            "cooldown_days": 5,
            "allow_short": True,
        }

    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "entry_type": ["donchian", "nrx", "bb_squeeze"],
            "entry_breakout_N": [20, 50, 100],
            "squeeze_window": [20, 50],
            "squeeze_quantile": [0.1, 0.2, 0.3],
            "atr_len": [14, 20],
            "k_stop": [1.5, 2.0, 3.0],
            "k_trail": [2.0, 3.0, 4.0],
            "cooldown_days": [0, 3, 5, 10],
            "allow_short": [True, False],
        }

    def get_required_columns(self) -> List[str]:
        return ["open", "high", "low", "close"]

    def validate_params(self):
        p = self.params
        if p["entry_type"] not in ("donchian", "nrx", "bb_squeeze"):
            raise ValueError("entry_type must be one of: donchian, nrx, bb_squeeze")
        if int(p["entry_breakout_N"]) <= 1:
            raise ValueError("entry_breakout_N must be > 1")
        if int(p["squeeze_window"]) <= 1:
            raise ValueError("squeeze_window must be > 1")
        q = float(p["squeeze_quantile"])
        if not (0.0 < q < 1.0):
            raise ValueError("squeeze_quantile must be in (0,1)")
        if int(p["atr_len"]) <= 1:
            raise ValueError("atr_len must be > 1")
        if float(p["k_stop"]) <= 0 or float(p["k_trail"]) <= 0:
            raise ValueError("k_stop/k_trail must be > 0")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        validate_data(data, self.get_required_columns())
        p = self.params

        close = data["close"].astype(float)
        high = data["high"].astype(float)
        low = data["low"].astype(float)

        entry_type: EntryType = p["entry_type"]
        N = int(p["entry_breakout_N"])
        sw = int(p["squeeze_window"])
        sq = float(p["squeeze_quantile"])
        atr_len = int(p["atr_len"])
        k_stop = float(p["k_stop"])
        k_trail = float(p["k_trail"])
        cooldown_days = int(p["cooldown_days"])
        allow_short = bool(p["allow_short"])

        atr = self._atr(data, atr_len)
        prev_atr = atr.shift(1)

        # Breakout levels
        donch_high = high.rolling(N).max().shift(1)
        donch_low = low.rolling(N).min().shift(1)

        # NRx proxy: today's range is in the bottom-rank of last N ranges
        daily_range = (high - low).astype(float)
        range_rank = daily_range.rolling(N).apply(lambda x: float(pd.Series(x).rank().iloc[-1]), raw=False)
        # rank 1 = smallest, rank N = largest
        is_nrx = (range_rank.shift(1) <= 2.0)  # NRx-ish: near the smallest of lookback

        # Bollinger squeeze: bandwidth below rolling quantile
        mid = close.rolling(sw).mean()
        std = close.rolling(sw).std()
        upper = mid + 2.0 * std
        lower = mid - 2.0 * std
        bandwidth = ((upper - lower) / mid.replace(0, np.nan)).astype(float)
        bw_thresh = bandwidth.rolling(sw).quantile(sq)
        in_squeeze = (bandwidth.shift(1) <= bw_thresh.shift(1))

        warmup = int(max(N, sw, atr_len) + 3)
        sig = pd.Series(0.0, index=data.index, dtype=float)
        st = _State()

        self._indicators = pd.DataFrame(
            {
                "close": close,
                "atr": atr,
                "donch_high_prev": donch_high,
                "donch_low_prev": donch_low,
                "daily_range": daily_range,
                "range_rank": range_rank,
                "bandwidth": bandwidth,
                "bw_thresh": bw_thresh,
            },
            index=data.index,
        )

        for i in range(warmup, len(data)):
            dt = data.index[i]
            c = float(close.iloc[i])
            h = float(high.iloc[i])
            l = float(low.iloc[i])
            a_entry = float(prev_atr.iloc[i]) if pd.notna(prev_atr.iloc[i]) else float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0
            a_now = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0.0

            # Cooldown enforcement
            if st.cooldown_until is not None and dt < st.cooldown_until:
                sig.iloc[i] = 0.0
                continue
            if st.cooldown_until is not None and dt >= st.cooldown_until:
                st.cooldown_until = None

            # Manage open position
            if st.pos_dir != 0:
                st.high_since = max(st.high_since, h)
                st.low_since = min(st.low_since, l)

                exit_now = False
                if a_now > 0:
                    if st.pos_dir > 0:
                        initial_stop = st.entry_price - k_stop * st.atr_at_entry
                        trail_stop = st.high_since - k_trail * a_now
                        if l <= max(initial_stop, trail_stop):
                            exit_now = True
                    else:
                        initial_stop = st.entry_price + k_stop * st.atr_at_entry
                        trail_stop = st.low_since + k_trail * a_now
                        if h >= min(initial_stop, trail_stop):
                            exit_now = True

                if exit_now:
                    st = _State()
                    if cooldown_days > 0:
                        st.cooldown_until = dt + pd.Timedelta(days=cooldown_days)
                    sig.iloc[i] = 0.0
                else:
                    sig.iloc[i] = float(st.pos_dir)
                continue

            # Flat: entry trigger depends on entry_type
            ok_setup = True
            if entry_type == "nrx":
                ok_setup = bool(is_nrx.iloc[i])
            elif entry_type == "bb_squeeze":
                ok_setup = bool(in_squeeze.iloc[i])

            if not ok_setup:
                sig.iloc[i] = 0.0
                continue

            long_break = pd.notna(donch_high.iloc[i]) and c > float(donch_high.iloc[i])
            short_break = pd.notna(donch_low.iloc[i]) and c < float(donch_low.iloc[i])

            if long_break:
                st.pos_dir = 1
            elif allow_short and short_break:
                st.pos_dir = -1
            else:
                st.pos_dir = 0

            if st.pos_dir != 0:
                st.entry_price = c
                st.atr_at_entry = a_entry
                st.high_since = h
                st.low_since = l
                sig.iloc[i] = float(st.pos_dir)
            else:
                sig.iloc[i] = 0.0

        self._signals = sig
        return sig

    @staticmethod
    def _atr(data: pd.DataFrame, period: int) -> pd.Series:
        high = data["high"].astype(float)
        low = data["low"].astype(float)
        close = data["close"].astype(float)
        prev_close = close.shift(1)
        tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / float(period), min_periods=period, adjust=False).mean()
        return atr


