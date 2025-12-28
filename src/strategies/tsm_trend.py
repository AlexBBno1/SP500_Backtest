"""
Time-Series Momentum / Trend Following (Long/Short)

Implements common trend families:
- Momentum sign
- EMA cross
- Breakout (Donchian) with channel exit

Supports:
- allow_short toggle
- ATR stop + trailing stop
- time stop
- pyramiding (increase exposure when trend continues)

Signals are generated without lookahead. Decisions use prior-bar indicator values,
and the engine executes on next-open when configured with execution_price="next_open".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Literal

import numpy as np
import pandas as pd

from .base import BaseStrategy, validate_data


SignalType = Literal["mom_sign", "ma_cross", "breakout"]


@dataclass
class _State:
    pos_dir: int = 0  # -1,0,1
    entry_price: float = 0.0
    entry_date: Optional[pd.Timestamp] = None
    atr_at_entry: float = 0.0
    high_since: float = -np.inf
    low_since: float = np.inf
    pyramids: int = 0
    last_add_ref: float = 0.0


class TimeSeriesMomentumStrategy(BaseStrategy):
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        default = self.get_default_params()
        if params:
            default.update(params)
        super().__init__(default)

    def get_default_params(self) -> Dict[str, Any]:
        return {
            "lookback_mom": 60,
            "signal_type": "mom_sign",  # mom_sign | ma_cross | breakout
            "breakout_N": 55,
            "exit_M": 20,
            "ema_fast": 20,
            "ema_slow": 150,
            "allow_short": True,
            "time_stop_days": None,  # None or int
            "atr_len": 14,
            "k_stop": 2.0,
            "k_trail": 3.0,
            "pyramiding": 0,  # 0..3
        }

    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "lookback_mom": [20, 60, 120, 252],
            "signal_type": ["mom_sign", "ma_cross", "breakout"],
            "breakout_N": [20, 55, 100, 200],
            "exit_M": [10, 20, 50],
            "ema_fast": [10, 20, 50],
            "ema_slow": [100, 150, 200],
            "allow_short": [True, False],
            "time_stop_days": [None, 10, 20, 60],
            "atr_len": [14, 20, 30],
            "k_stop": [1.5, 2.0, 3.0, 4.0],
            "k_trail": [2.0, 3.0, 4.0, 5.0],
            "pyramiding": [0, 1, 2, 3],
        }

    def get_required_columns(self) -> List[str]:
        return ["open", "high", "low", "close"]

    def validate_params(self):
        p = self.params
        if p["signal_type"] not in ("mom_sign", "ma_cross", "breakout"):
            raise ValueError("signal_type must be one of: mom_sign, ma_cross, breakout")
        if int(p["lookback_mom"]) <= 1:
            raise ValueError("lookback_mom must be > 1")
        if int(p["breakout_N"]) <= 1:
            raise ValueError("breakout_N must be > 1")
        if int(p["exit_M"]) <= 1:
            raise ValueError("exit_M must be > 1")
        if int(p["ema_fast"]) <= 1 or int(p["ema_slow"]) <= 1:
            raise ValueError("ema_fast/ema_slow must be > 1")
        if int(p["atr_len"]) <= 1:
            raise ValueError("atr_len must be > 1")
        if float(p["k_stop"]) <= 0 or float(p["k_trail"]) <= 0:
            raise ValueError("k_stop/k_trail must be > 0")
        if int(p["pyramiding"]) < 0:
            raise ValueError("pyramiding must be >= 0")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        validate_data(data, self.get_required_columns())

        p = self.params
        close = data["close"].astype(float)
        high = data["high"].astype(float)
        low = data["low"].astype(float)

        signal_type: SignalType = p["signal_type"]
        allow_short = bool(p["allow_short"])
        lookback = int(p["lookback_mom"])
        N = int(p["breakout_N"])
        M = int(p["exit_M"])
        ema_fast = int(p["ema_fast"])
        ema_slow = int(p["ema_slow"])
        atr_len = int(p["atr_len"])
        k_stop = float(p["k_stop"])
        k_trail = float(p["k_trail"])
        pyramiding = int(p["pyramiding"])
        time_stop_days = p.get("time_stop_days")
        time_stop_days = None if time_stop_days in (None, "None") else int(time_stop_days)

        # Indicators
        mom = close.pct_change(lookback)
        fast = close.ewm(span=ema_fast, adjust=False).mean()
        slow = close.ewm(span=ema_slow, adjust=False).mean()

        donch_high = high.rolling(N).max()
        donch_low = low.rolling(N).min()
        exit_low = low.rolling(M).min()
        exit_high = high.rolling(M).max()

        atr = self._atr(data, atr_len)

        # Use prior-bar indicator values (no lookahead)
        prev_mom = mom.shift(1)
        prev_fast = fast.shift(1)
        prev_slow = slow.shift(1)
        prev_dh = donch_high.shift(1)
        prev_dl = donch_low.shift(1)
        prev_exit_low = exit_low.shift(1)
        prev_exit_high = exit_high.shift(1)
        prev_atr = atr.shift(1)

        warmup = int(max(lookback, N, M, ema_slow, atr_len) + 2)
        sig = pd.Series(0.0, index=data.index, dtype=float)

        st = _State()

        # Save indicators for debugging
        self._indicators = pd.DataFrame(
            {
                "close": close,
                "mom": mom,
                "ema_fast": fast,
                "ema_slow": slow,
                "donch_high": donch_high,
                "donch_low": donch_low,
                "exit_low": exit_low,
                "exit_high": exit_high,
                "atr": atr,
            },
            index=data.index,
        )

        for i in range(warmup, len(data)):
            dt = data.index[i]
            c = float(close.iloc[i])
            h = float(high.iloc[i])
            l = float(low.iloc[i])
            a_prev = float(prev_atr.iloc[i]) if pd.notna(prev_atr.iloc[i]) else np.nan
            a_now = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else np.nan

            desired_dir = 0

            # Determine desired direction (entries / reversals)
            if signal_type == "mom_sign":
                m = float(prev_mom.iloc[i]) if pd.notna(prev_mom.iloc[i]) else 0.0
                desired_dir = int(np.sign(m))
            elif signal_type == "ma_cross":
                f = float(prev_fast.iloc[i]) if pd.notna(prev_fast.iloc[i]) else np.nan
                s = float(prev_slow.iloc[i]) if pd.notna(prev_slow.iloc[i]) else np.nan
                desired_dir = 1 if (pd.notna(f) and pd.notna(s) and f > s) else -1
            else:  # breakout
                dh = prev_dh.iloc[i]
                dl = prev_dl.iloc[i]
                if pd.notna(dh) and c > float(dh):
                    desired_dir = 1
                elif pd.notna(dl) and c < float(dl):
                    desired_dir = -1
                else:
                    desired_dir = 0

            if not allow_short and desired_dir < 0:
                desired_dir = 0

            # Manage open position
            if st.pos_dir != 0:
                st.high_since = max(st.high_since, h)
                st.low_since = min(st.low_since, l)

                # Exit conditions
                exit_now = False

                # Channel exit for breakout
                if signal_type == "breakout":
                    if st.pos_dir > 0 and pd.notna(prev_exit_low.iloc[i]) and c < float(prev_exit_low.iloc[i]):
                        exit_now = True
                    if st.pos_dir < 0 and pd.notna(prev_exit_high.iloc[i]) and c > float(prev_exit_high.iloc[i]):
                        exit_now = True

                # ATR stops
                if not exit_now and pd.notna(a_now) and a_now > 0:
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

                # Time stop
                if not exit_now and time_stop_days is not None and st.entry_date is not None:
                    held = (dt - st.entry_date).days
                    if held >= int(time_stop_days):
                        exit_now = True

                if exit_now:
                    st = _State()  # flat
                    sig.iloc[i] = 0.0
                    continue

                # If not exiting, optionally pyramid
                base_mag = 1.0 + float(st.pyramids)
                if pyramiding > 0:
                    if st.pos_dir > 0:
                        # Add when making new highs (close-based)
                        if st.pyramids < pyramiding and c > st.last_add_ref and c >= st.high_since:
                            st.pyramids += 1
                            st.last_add_ref = c
                    else:
                        if st.pyramids < pyramiding and c < st.last_add_ref and c <= st.low_since:
                            st.pyramids += 1
                            st.last_add_ref = c
                base_mag = 1.0 + float(st.pyramids)

                # Allow reversal for mom_sign / ma_cross (trend flip)
                if signal_type in ("mom_sign", "ma_cross") and desired_dir != 0 and desired_dir != st.pos_dir:
                    # Reverse position on next execution (engine handles)
                    st.pos_dir = desired_dir
                    st.entry_price = c
                    st.entry_date = dt
                    st.atr_at_entry = float(a_prev) if pd.notna(a_prev) else float(a_now) if pd.notna(a_now) else 0.0
                    st.high_since = h
                    st.low_since = l
                    st.pyramids = 0
                    st.last_add_ref = c
                    base_mag = 1.0

                sig.iloc[i] = float(st.pos_dir) * base_mag
                continue

            # Flat: enter if desired_dir != 0
            if desired_dir != 0:
                st.pos_dir = int(desired_dir)
                st.entry_price = c
                st.entry_date = dt
                st.atr_at_entry = float(a_prev) if pd.notna(a_prev) else float(a_now) if pd.notna(a_now) else 0.0
                st.high_since = h
                st.low_since = l
                st.pyramids = 0
                st.last_add_ref = c
                sig.iloc[i] = float(st.pos_dir) * 1.0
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


