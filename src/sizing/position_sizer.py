"""
PositionSizer
=============

Strategy-agnostic position sizing / leverage overlays.

Design goals (per project requirements):
- Daily data MVP, expandable to intraday later
- No lookahead: sizing for bar T uses information available up to bar T-1
- Works as an overlay: strategy produces direction (-1/0/1), sizer produces magnitude (>=0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Literal

import numpy as np
import pandas as pd


SizerMode = Literal["fixed_leverage", "volatility_targeting"]


@dataclass
class PositionSizerConfig:
    # Mode selection
    mode: SizerMode = "volatility_targeting"

    # Fixed leverage
    fixed_leverage: float = 1.0

    # Vol targeting
    target_vol_annual: float = 0.20  # 20%
    vol_est_window: int = 20
    leverage_cap: float = 3.0
    leverage_floor: float = 0.0

    # Max risk stop (simple market drawdown stop as MVP)
    # If underlying drawdown from peak exceeds this threshold -> reduce exposure.
    max_drawdown_stop: Optional[float] = None  # e.g. 0.30
    # When to re-allow risk after stop triggers: require drawdown <= threshold * recover_frac
    dd_recover_frac: float = 0.5

    # Rebalance frequency for sizing
    rebalance_freq: Literal["daily", "weekly"] = "daily"


class PositionSizer:
    """
    Produces an exposure multiplier series aligned to data.index.

    Output is a non-negative float series (0..cap), where 1.0 means "base exposure".
    """

    def __init__(self, config: Optional[PositionSizerConfig] = None):
        self.config = config or PositionSizerConfig()

    def get_exposure_multiplier(self, data: pd.DataFrame, price_col: str = "close") -> pd.Series:
        cfg = self.config
        idx = data.index

        if price_col not in data.columns:
            raise ValueError(f"Missing price column '{price_col}' for sizing")

        if cfg.mode == "fixed_leverage":
            lev = pd.Series(float(cfg.fixed_leverage), index=idx, dtype=float)
        elif cfg.mode == "volatility_targeting":
            lev = self._vol_target_leverage(data[price_col])
        else:
            raise ValueError(f"Unknown sizer mode: {cfg.mode}")

        # Optional market drawdown stop (MVP): based on underlying close drawdown.
        if cfg.max_drawdown_stop is not None and cfg.max_drawdown_stop > 0:
            dd = self._underlying_drawdown(data[price_col])
            lev = self._apply_drawdown_stop(lev, dd, cfg.max_drawdown_stop, cfg.dd_recover_frac)

        # Rebalance frequency: sample-and-hold leverage between rebalances.
        if cfg.rebalance_freq == "weekly":
            lev = lev.resample("W-FRI").last().reindex(idx).ffill().fillna(0.0)
        else:
            lev = lev.copy()

        # No lookahead: today's leverage uses yesterday's information
        lev = lev.shift(1).fillna(0.0)

        # Clamp
        lev = lev.clip(lower=float(cfg.leverage_floor), upper=float(cfg.leverage_cap))
        return lev.astype(float)

    def _vol_target_leverage(self, close: pd.Series) -> pd.Series:
        cfg = self.config
        rets = close.pct_change()
        vol_daily = rets.rolling(int(cfg.vol_est_window), min_periods=int(cfg.vol_est_window)).std()
        vol_annual = vol_daily * np.sqrt(252.0)

        # Avoid division by zero / tiny vol
        vol_annual = vol_annual.replace([0.0, -0.0], np.nan)
        lev = float(cfg.target_vol_annual) / vol_annual
        lev = lev.replace([np.inf, -np.inf], np.nan).fillna(float(cfg.leverage_cap))
        return lev.astype(float)

    @staticmethod
    def _underlying_drawdown(close: pd.Series) -> pd.Series:
        peak = close.cummax()
        dd = (close / peak) - 1.0
        return dd.astype(float)

    @staticmethod
    def _apply_drawdown_stop(
        lev: pd.Series, dd: pd.Series, threshold: float, recover_frac: float
    ) -> pd.Series:
        # dd is negative; threshold is positive fraction like 0.3 (30%)
        stop_dd = -abs(float(threshold))
        recover_dd = -abs(float(threshold)) * float(recover_frac)

        out = lev.copy()
        in_stop = False
        for i in range(len(out)):
            if not in_stop and dd.iloc[i] <= stop_dd:
                in_stop = True
            elif in_stop and dd.iloc[i] >= recover_dd:
                in_stop = False

            if in_stop:
                out.iloc[i] = 0.0
        return out


