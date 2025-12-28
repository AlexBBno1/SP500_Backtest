"""
Moving Average Crossover Strategy.

Classic trend-following strategy that generates signals when a short-term
moving average crosses above/below a long-term moving average.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np

from .base import BaseStrategy, validate_data


class MACrossoverStrategy(BaseStrategy):
    """
    Moving Average Crossover Strategy.
    
    Long signal: Short MA crosses above Long MA
    Short signal: Short MA crosses below Long MA
    
    Parameters:
        short_window: Period for short moving average
        long_window: Period for long moving average
        ma_type: Type of moving average ('sma' or 'ema')
        price_column: Column to use for MA calculation
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "short_window": 10,
            "long_window": 30,
            "ma_type": "sma",
            "price_column": "close",
        }
    
    def validate_params(self):
        """Validate strategy parameters."""
        short = self.params.get("short_window", 10)
        long = self.params.get("long_window", 30)
        ma_type = self.params.get("ma_type", "sma")
        
        if short <= 0:
            raise ValueError("short_window must be positive")
        if long <= 0:
            raise ValueError("long_window must be positive")
        if short >= long:
            raise ValueError("short_window must be less than long_window")
        if ma_type not in ["sma", "ema"]:
            raise ValueError("ma_type must be 'sma' or 'ema'")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Return parameter grid for optimization."""
        return {
            "short_window": [5, 10, 15, 20, 25],
            "long_window": [30, 50, 75, 100, 150, 200],
            "ma_type": ["sma", "ema"],
        }
    
    def get_required_columns(self) -> List[str]:
        return [self.params.get("price_column", "close")]
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on MA crossover.
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            Series of signals (1, -1, 0)
        """
        validate_data(data, self.get_required_columns())
        
        short_window = self.params["short_window"]
        long_window = self.params["long_window"]
        ma_type = self.params.get("ma_type", "sma")
        price_col = self.params.get("price_column", "close")
        
        prices = data[price_col]
        
        # Calculate moving averages
        if ma_type == "sma":
            short_ma = prices.rolling(window=short_window).mean()
            long_ma = prices.rolling(window=long_window).mean()
        else:  # ema
            short_ma = prices.ewm(span=short_window, adjust=False).mean()
            long_ma = prices.ewm(span=long_window, adjust=False).mean()
        
        # Store indicators for debugging
        self._indicators = pd.DataFrame({
            "price": prices,
            "short_ma": short_ma,
            "long_ma": long_ma,
        }, index=data.index)
        
        # Generate signals
        # 1 when short > long (uptrend), -1 when short < long (downtrend)
        signals = pd.Series(0, index=data.index, dtype=int)
        
        # Only generate signals after we have enough data for both MAs
        valid_idx = data.index[long_window - 1:]
        
        signals.loc[valid_idx] = np.where(
            short_ma.loc[valid_idx] > long_ma.loc[valid_idx],
            1,  # Long
            -1  # Short
        )
        
        self._signals = signals
        return signals


class TripleMAStrategy(BaseStrategy):
    """
    Triple Moving Average Strategy.
    
    Uses three moving averages for confirmation:
    - Fast, Medium, Slow
    
    Long: Fast > Medium > Slow (all aligned up)
    Short: Fast < Medium < Slow (all aligned down)
    Flat: Otherwise
    
    More conservative than simple crossover, fewer whipsaws.
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "fast_window": 5,
            "medium_window": 20,
            "slow_window": 50,
            "ma_type": "ema",
            "price_column": "close",
        }
    
    def validate_params(self):
        fast = self.params.get("fast_window", 5)
        medium = self.params.get("medium_window", 20)
        slow = self.params.get("slow_window", 50)
        
        if not (0 < fast < medium < slow):
            raise ValueError("Windows must satisfy: 0 < fast < medium < slow")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "fast_window": [3, 5, 8, 10],
            "medium_window": [15, 20, 30],
            "slow_window": [50, 75, 100, 150],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate signals based on triple MA alignment."""
        validate_data(data, self.get_required_columns())
        
        fast = self.params["fast_window"]
        medium = self.params["medium_window"]
        slow = self.params["slow_window"]
        ma_type = self.params.get("ma_type", "ema")
        price_col = self.params.get("price_column", "close")
        
        prices = data[price_col]
        
        # Calculate MAs
        if ma_type == "sma":
            fast_ma = prices.rolling(window=fast).mean()
            medium_ma = prices.rolling(window=medium).mean()
            slow_ma = prices.rolling(window=slow).mean()
        else:
            fast_ma = prices.ewm(span=fast, adjust=False).mean()
            medium_ma = prices.ewm(span=medium, adjust=False).mean()
            slow_ma = prices.ewm(span=slow, adjust=False).mean()
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "fast_ma": fast_ma,
            "medium_ma": medium_ma,
            "slow_ma": slow_ma,
        }, index=data.index)
        
        # Generate signals
        signals = pd.Series(0, index=data.index, dtype=int)
        
        # Long: fast > medium > slow
        long_condition = (fast_ma > medium_ma) & (medium_ma > slow_ma)
        # Short: fast < medium < slow
        short_condition = (fast_ma < medium_ma) & (medium_ma < slow_ma)
        
        signals[long_condition] = 1
        signals[short_condition] = -1
        
        self._signals = signals
        return signals


