"""
Strategy wrapper utilities.

Implements a non-invasive overlay so we can apply PositionSizer (leverage/vol targeting)
without putting sizing logic inside each strategy, and without touching the backtest engine.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import numpy as np

from .base import BaseStrategy
from ..sizing.position_sizer import PositionSizer, PositionSizerConfig


class SizedStrategy(BaseStrategy):
    """
    Wrap another BaseStrategy and apply a PositionSizer multiplier.

    Base strategy should output direction-only signals (-1/0/1). This wrapper outputs
    fractional exposure signals (e.g. 2.0 = 2x long, -1.5 = 1.5x short).
    """

    def __init__(
        self,
        base_strategy: BaseStrategy,
        sizer_config: Optional[PositionSizerConfig] = None,
        allow_short: Optional[bool] = None,
        price_col_for_sizing: str = "close",
    ):
        self.base_strategy = base_strategy
        self.sizer = PositionSizer(sizer_config)
        self.allow_short = allow_short
        self.price_col_for_sizing = price_col_for_sizing

        # Represent wrapper params for logging/serialization
        params: Dict[str, Any] = {
            "base_strategy": self.base_strategy.to_dict(),
            "sizer_config": (sizer_config.__dict__ if sizer_config else PositionSizerConfig().__dict__),
            "allow_short": allow_short,
        }
        super().__init__(params=params)
        self.name = f"Sized({self.base_strategy.name})"

    def get_param_grid(self) -> Dict[str, list]:
        return {}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        base = self.base_strategy.generate_signals(data).astype(float)
        base_dir = np.sign(base).astype(float)
        base_mag = np.abs(base).astype(float)
        if self.allow_short is False:
            base_dir = base_dir.clip(lower=0.0)
            base_mag = base_mag.where(base_dir > 0.0, 0.0)

        lev = self.sizer.get_exposure_multiplier(data, price_col=self.price_col_for_sizing).astype(float)
        sig = (base_dir * base_mag * lev).astype(float)
        sig = sig.reindex(data.index).fillna(0.0)

        self._signals = sig
        # expose underlying indicators too
        self._indicators = self.base_strategy.get_indicators()
        return sig


