"""
Regime Switching Strategy (Bull/Bear different behavior)

Regime detection options:
1) price vs MA (EMA)
2) volatility regime (realized vol quantile)

Behavior:
- bull regime: long trend following (simple)
- bear regime: either cash or short trend

Leverage knobs are *base* exposure levels; PositionSizer (vol targeting / clamp)
can further scale the exposure outside the strategy via SizedStrategy wrapper.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional, Literal

import numpy as np
import pandas as pd

from .base import BaseStrategy, validate_data


RegimeType = Literal["ma", "vol"]
BearMode = Literal["cash", "short_trend"]


class RegimeSwitchingStrategy(BaseStrategy):
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        default = self.get_default_params()
        if params:
            default.update(params)
        super().__init__(default)

    def get_default_params(self) -> Dict[str, Any]:
        return {
            "regime_type": "ma",  # ma | vol
            "regime_ma_len": 200,
            "vol_window": 60,
            "vol_threshold_quantile": 0.7,
            "bear_mode": "cash",  # cash | short_trend
            "leverage_bull": 1.0,
            "leverage_bear": 0.0,
            "rebalance_freq": "daily",  # daily | weekly (informational; sizing wrapper handles leverage rebal)
        }

    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "regime_type": ["ma", "vol"],
            "regime_ma_len": [150, 200, 250],
            "vol_window": [20, 60],
            "vol_threshold_quantile": [0.6, 0.7, 0.8],
            "bear_mode": ["cash", "short_trend"],
            "leverage_bull": [1.0, 1.5, 2.0, 3.0],
            "leverage_bear": [0.0, 0.5, 1.0, 1.5],
            "rebalance_freq": ["daily", "weekly"],
        }

    def get_required_columns(self) -> List[str]:
        return ["close"]

    def validate_params(self):
        p = self.params
        if p["regime_type"] not in ("ma", "vol"):
            raise ValueError("regime_type must be one of: ma, vol")
        if p["bear_mode"] not in ("cash", "short_trend"):
            raise ValueError("bear_mode must be one of: cash, short_trend")
        if int(p["regime_ma_len"]) <= 1:
            raise ValueError("regime_ma_len must be > 1")
        if int(p["vol_window"]) <= 1:
            raise ValueError("vol_window must be > 1")
        q = float(p["vol_threshold_quantile"])
        if not (0.0 < q < 1.0):
            raise ValueError("vol_threshold_quantile must be in (0,1)")
        if float(p["leverage_bull"]) <= 0:
            raise ValueError("leverage_bull must be > 0")
        if float(p["leverage_bear"]) < 0:
            raise ValueError("leverage_bear must be >= 0")
        if p["rebalance_freq"] not in ("daily", "weekly"):
            raise ValueError("rebalance_freq must be daily or weekly")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        validate_data(data, self.get_required_columns())
        p = self.params

        close = data["close"].astype(float)
        regime_type: RegimeType = p["regime_type"]
        ma_len = int(p["regime_ma_len"])
        vol_w = int(p["vol_window"])
        vol_q = float(p["vol_threshold_quantile"])
        bear_mode: BearMode = p["bear_mode"]
        lev_bull = float(p["leverage_bull"])
        lev_bear = float(p["leverage_bear"])

        ema = close.ewm(span=ma_len, adjust=False).mean()
        prev_ema = ema.shift(1)

        # Vol regime: realized vol annualized; define "bull" as low vol
        rets = close.pct_change()
        vol = rets.rolling(vol_w).std() * np.sqrt(252.0)
        # Use a rolling quantile threshold to avoid future data
        # Threshold computed on a longer window (252) for stability
        vol_thr = vol.rolling(252, min_periods=252).quantile(vol_q)
        prev_vol = vol.shift(1)
        prev_thr = vol_thr.shift(1)

        warmup = int(max(ma_len, vol_w, 252) + 3)
        sig = pd.Series(0.0, index=data.index, dtype=float)

        # Bull/bear regime series
        if regime_type == "ma":
            is_bull = close > prev_ema
        else:
            is_bull = (prev_vol <= prev_thr).fillna(False)

        # Trend direction inside each regime (simple): close vs EMA
        trend_up = close > prev_ema
        trend_dn = close < prev_ema

        for i in range(warmup, len(data)):
            if bool(is_bull.iloc[i]):
                # bull: trend-follow long only (base leverage applied)
                sig.iloc[i] = lev_bull if bool(trend_up.iloc[i]) else 0.0
            else:
                # bear
                if bear_mode == "cash":
                    sig.iloc[i] = 0.0
                else:
                    # short trend when down, else flat
                    sig.iloc[i] = -lev_bear if bool(trend_dn.iloc[i]) else 0.0

        self._indicators = pd.DataFrame(
            {
                "close": close,
                "ema": ema,
                "vol_ann": vol,
                "vol_thr": vol_thr,
                "is_bull": is_bull.astype(int),
            },
            index=data.index,
        )
        self._signals = sig
        return sig


