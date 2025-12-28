"""
Base strategy class and signal definitions.

All trading strategies must inherit from BaseStrategy and implement the
required abstract methods.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Union
from enum import IntEnum
import pandas as pd
import numpy as np


class SignalDirection(IntEnum):
    """Trading signal direction."""
    SHORT = -1
    FLAT = 0
    LONG = 1


@dataclass
class Signal:
    """
    Trading signal with direction and metadata.
    
    Attributes:
        date: Signal timestamp
        direction: 1 for long, -1 for short, 0 for flat
        strength: Signal strength/confidence (0-1)
        metadata: Additional signal information
    """
    date: pd.Timestamp
    direction: int  # 1: Long, -1: Short, 0: Flat
    strength: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate signal values."""
        assert self.direction in [-1, 0, 1], "Direction must be -1, 0, or 1"
        assert 0 <= self.strength <= 1, "Strength must be between 0 and 1"
    
    @property
    def is_long(self) -> bool:
        return self.direction == 1
    
    @property
    def is_short(self) -> bool:
        return self.direction == -1
    
    @property
    def is_flat(self) -> bool:
        return self.direction == 0


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.
    
    Subclasses must implement:
    - generate_signals(): Generate trading signals from data
    - get_param_grid(): Return parameter grid for optimization
    
    Optional overrides:
    - validate_params(): Validate parameter values
    - get_required_columns(): List of required data columns
    """
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize the strategy with parameters.
        
        Args:
            params: Strategy parameters. Uses defaults if not provided.
        """
        self.params = params or self.get_default_params()
        self.name = self.__class__.__name__
        self.validate_params()
        
        # Tracking
        self._signals: Optional[pd.Series] = None
        self._indicators: Optional[pd.DataFrame] = None
    
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals from market data.
        
        Args:
            data: DataFrame with OHLCV data. Index should be DatetimeIndex.
                  Required columns depend on strategy (usually at least 'close').
        
        Returns:
            pd.Series: Signal direction for each date.
                       Index: DatetimeIndex matching input data
                       Values: 1 (long), -1 (short), 0 (flat)
        
        Example:
            >>> strategy = MACrossoverStrategy({'short_window': 10, 'long_window': 30})
            >>> signals = strategy.generate_signals(data)
            >>> signals.head()
            2020-01-01    0
            2020-01-02    0
            2020-01-03    1
            ...
        """
        pass
    
    @abstractmethod
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """
        Return the parameter grid for optimization.
        
        Returns:
            Dict mapping parameter names to lists of values to try.
        
        Example:
            >>> strategy.get_param_grid()
            {'short_window': [5, 10, 20], 'long_window': [30, 50, 100]}
        """
        pass
    
    def get_default_params(self) -> Dict[str, Any]:
        """
        Return default parameter values.
        
        Override this method to set strategy-specific defaults.
        """
        return {}
    
    def validate_params(self):
        """
        Validate current parameter values.
        
        Override to add strategy-specific validation.
        Raises ValueError if parameters are invalid.
        """
        pass
    
    def get_required_columns(self) -> List[str]:
        """
        Return list of required data columns.
        
        Override if strategy needs specific columns beyond 'close'.
        """
        return ['close']
    
    def get_indicators(self) -> Optional[pd.DataFrame]:
        """
        Return the indicators calculated during signal generation.
        
        Useful for debugging and visualization.
        """
        return self._indicators
    
    def get_last_signals(self) -> Optional[pd.Series]:
        """Return the last generated signals."""
        return self._signals
    
    def __repr__(self) -> str:
        params_str = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({params_str})"
    
    def __str__(self) -> str:
        return self.__repr__()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert strategy to dictionary for serialization."""
        return {
            "name": self.name,
            "params": self.params,
            "class": self.__class__.__name__,
        }
    
    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "BaseStrategy":
        """Create strategy from dictionary."""
        return cls(params=config.get("params", {}))


class CompositeStrategy(BaseStrategy):
    """
    Combine multiple strategies with configurable logic.
    
    Supports:
    - AND: All strategies must agree
    - OR: Any strategy triggers
    - VOTE: Majority vote
    - WEIGHTED: Weighted combination
    """
    
    def __init__(
        self,
        strategies: List[BaseStrategy],
        combination: str = "vote",
        weights: Optional[List[float]] = None
    ):
        """
        Initialize composite strategy.
        
        Args:
            strategies: List of strategies to combine
            combination: How to combine signals ('and', 'or', 'vote', 'weighted')
            weights: Weights for each strategy (required for 'weighted')
        """
        self.strategies = strategies
        self.combination = combination.lower()
        self.weights = weights or [1.0] * len(strategies)
        
        assert len(self.weights) == len(strategies), "Weights must match strategies"
        
        # Build params from sub-strategies
        params = {
            "combination": combination,
            "strategies": [s.to_dict() for s in strategies],
        }
        
        super().__init__(params)
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate combined signals from all strategies."""
        all_signals = pd.DataFrame()
        
        for i, strategy in enumerate(self.strategies):
            signals = strategy.generate_signals(data)
            all_signals[f"strategy_{i}"] = signals
        
        if self.combination == "and":
            # All must agree on direction
            combined = all_signals.apply(
                lambda row: row.iloc[0] if (row == row.iloc[0]).all() else 0,
                axis=1
            )
        elif self.combination == "or":
            # Any non-zero signal wins (first non-zero)
            combined = all_signals.apply(
                lambda row: next((v for v in row if v != 0), 0),
                axis=1
            )
        elif self.combination == "vote":
            # Majority vote
            combined = all_signals.apply(
                lambda row: int(np.sign(row.sum())),
                axis=1
            )
        elif self.combination == "weighted":
            # Weighted sum
            weighted = all_signals.mul(self.weights, axis=1).sum(axis=1)
            combined = weighted.apply(lambda x: int(np.sign(x)) if abs(x) > 0.5 else 0)
        else:
            raise ValueError(f"Unknown combination method: {self.combination}")
        
        self._signals = combined
        return combined
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Return combined parameter grid."""
        # For composite, we don't typically do grid search
        # Instead, optimize individual strategies
        return {}
    
    def get_default_params(self) -> Dict[str, Any]:
        return {"combination": "vote"}


def validate_data(data: pd.DataFrame, required_columns: List[str]) -> bool:
    """
    Validate that data has required columns.
    
    Args:
        data: Input DataFrame
        required_columns: List of required column names
        
    Returns:
        True if valid
        
    Raises:
        ValueError if missing columns
    """
    missing = [c for c in required_columns if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return True


