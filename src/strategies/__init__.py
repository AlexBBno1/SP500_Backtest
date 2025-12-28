"""
Strategy module containing trading strategy implementations.

All strategies inherit from BaseStrategy and follow the plug-in architecture.
"""

from .base import BaseStrategy, Signal
from .ma_crossover import MACrossoverStrategy
from .rsi import RSIStrategy
from .macd import MACDStrategy
from .bollinger import BollingerBandsStrategy
from .trend_filtered_donchian_atr import TrendFilteredDonchianATRStrategy
from .tsm_trend import TimeSeriesMomentumStrategy
from .volatility_breakout import VolatilityBreakoutStrategy
from .regime_switching import RegimeSwitchingStrategy
from .mean_reversion_trend import MeanReversionTrendFilterStrategy
from .wrapper import SizedStrategy

# Strategy registry for dynamic loading
STRATEGY_REGISTRY = {
    "ma_crossover": MACrossoverStrategy,
    "rsi": RSIStrategy,
    "macd": MACDStrategy,
    "bollinger": BollingerBandsStrategy,
    "donchian_atr": TrendFilteredDonchianATRStrategy,
    "trend_donchian": TrendFilteredDonchianATRStrategy,  # Alias
    # New strategy families
    "tsm_trend": TimeSeriesMomentumStrategy,
    "trend_following": TimeSeriesMomentumStrategy,  # Alias
    "vol_breakout": VolatilityBreakoutStrategy,
    "regime_switch": RegimeSwitchingStrategy,
    "meanrev_trend": MeanReversionTrendFilterStrategy,
}

def register_strategy(name: str, strategy_cls, overwrite: bool = False) -> None:
    """Register a strategy class into the global registry."""
    if (name in STRATEGY_REGISTRY) and not overwrite:
        raise ValueError(f"Strategy '{name}' already exists. Use overwrite=True.")
    STRATEGY_REGISTRY[name] = strategy_cls

def get_strategy(name: str):
    """Get strategy class by name."""
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(STRATEGY_REGISTRY.keys())}")
    return STRATEGY_REGISTRY[name]

def list_strategies():
    """List all available strategies."""
    return list(STRATEGY_REGISTRY.keys())

__all__ = [
    "BaseStrategy",
    "Signal",
    "MACrossoverStrategy",
    "RSIStrategy",
    "MACDStrategy",
    "BollingerBandsStrategy",
    "TrendFilteredDonchianATRStrategy",
    "TimeSeriesMomentumStrategy",
    "VolatilityBreakoutStrategy",
    "RegimeSwitchingStrategy",
    "MeanReversionTrendFilterStrategy",
    "SizedStrategy",
    "get_strategy",
    "list_strategies",
    "STRATEGY_REGISTRY",
    "register_strategy",
]


