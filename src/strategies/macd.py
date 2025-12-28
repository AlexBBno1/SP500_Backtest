"""
MACD (Moving Average Convergence Divergence) Strategy.

Trend-following momentum strategy using MACD indicator.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np

from .base import BaseStrategy, validate_data


class MACDStrategy(BaseStrategy):
    """
    MACD Strategy.
    
    Classic MACD approach:
    - Long when MACD line crosses above Signal line
    - Short when MACD line crosses below Signal line
    
    MACD = EMA(fast) - EMA(slow)
    Signal = EMA(MACD, signal_period)
    
    Parameters:
        fast_period: Fast EMA period (default: 12)
        slow_period: Slow EMA period (default: 26)
        signal_period: Signal line EMA period (default: 9)
        price_column: Column to use for calculation
        use_histogram: Whether to use histogram for signals
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "fast_period": 12,
            "slow_period": 26,
            "signal_period": 9,
            "price_column": "close",
            "use_histogram": False,
        }
    
    def validate_params(self):
        """Validate strategy parameters."""
        fast = self.params.get("fast_period", 12)
        slow = self.params.get("slow_period", 26)
        signal = self.params.get("signal_period", 9)
        
        if fast <= 0 or slow <= 0 or signal <= 0:
            raise ValueError("All periods must be positive")
        if fast >= slow:
            raise ValueError("fast_period must be less than slow_period")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Return parameter grid for optimization."""
        return {
            "fast_period": [8, 10, 12, 15],
            "slow_period": [20, 26, 30, 35],
            "signal_period": [7, 9, 12],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on MACD crossover.
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            Series of signals (1, -1, 0)
        """
        validate_data(data, self.get_required_columns())
        
        fast = self.params["fast_period"]
        slow = self.params["slow_period"]
        signal_period = self.params["signal_period"]
        price_col = self.params.get("price_column", "close")
        use_histogram = self.params.get("use_histogram", False)
        
        prices = data[price_col]
        
        # Calculate MACD components
        fast_ema = prices.ewm(span=fast, adjust=False).mean()
        slow_ema = prices.ewm(span=slow, adjust=False).mean()
        
        macd_line = fast_ema - slow_ema
        signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
        histogram = macd_line - signal_line
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "fast_ema": fast_ema,
            "slow_ema": slow_ema,
            "macd": macd_line,
            "signal": signal_line,
            "histogram": histogram,
        }, index=data.index)
        
        # Generate signals
        signals = pd.Series(0, index=data.index, dtype=int)
        
        if use_histogram:
            # Use histogram direction
            signals[histogram > 0] = 1
            signals[histogram < 0] = -1
        else:
            # Use MACD vs Signal line
            signals[macd_line > signal_line] = 1
            signals[macd_line < signal_line] = -1
        
        # Clear signals during warmup period
        warmup = slow + signal_period
        signals.iloc[:warmup] = 0
        
        self._signals = signals
        return signals


class MACDHistogramStrategy(BaseStrategy):
    """
    MACD Histogram Momentum Strategy.
    
    Trades based on histogram momentum:
    - Long when histogram is positive AND increasing
    - Short when histogram is negative AND decreasing
    - Flat otherwise
    
    More conservative than simple MACD crossover.
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "fast_period": 12,
            "slow_period": 26,
            "signal_period": 9,
            "momentum_periods": 2,  # Histogram must be moving in direction for N periods
            "price_column": "close",
        }
    
    def validate_params(self):
        fast = self.params.get("fast_period", 12)
        slow = self.params.get("slow_period", 26)
        momentum = self.params.get("momentum_periods", 2)
        
        if fast >= slow:
            raise ValueError("fast_period must be less than slow_period")
        if momentum < 1:
            raise ValueError("momentum_periods must be at least 1")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "fast_period": [10, 12, 15],
            "slow_period": [24, 26, 30],
            "signal_period": [7, 9, 11],
            "momentum_periods": [1, 2, 3],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate signals based on histogram momentum."""
        validate_data(data, self.get_required_columns())
        
        fast = self.params["fast_period"]
        slow = self.params["slow_period"]
        signal_period = self.params["signal_period"]
        momentum_periods = self.params.get("momentum_periods", 2)
        price_col = self.params.get("price_column", "close")
        
        prices = data[price_col]
        
        # Calculate MACD
        fast_ema = prices.ewm(span=fast, adjust=False).mean()
        slow_ema = prices.ewm(span=slow, adjust=False).mean()
        macd_line = fast_ema - slow_ema
        signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
        histogram = macd_line - signal_line
        
        # Calculate histogram momentum
        hist_change = histogram.diff()
        
        # Count consecutive increases/decreases
        hist_increasing = (hist_change > 0).astype(int)
        hist_decreasing = (hist_change < 0).astype(int)
        
        # Rolling sum to check momentum persistence
        increasing_streak = hist_increasing.rolling(momentum_periods).sum()
        decreasing_streak = hist_decreasing.rolling(momentum_periods).sum()
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "macd": macd_line,
            "signal": signal_line,
            "histogram": histogram,
            "hist_change": hist_change,
        }, index=data.index)
        
        # Generate signals
        signals = pd.Series(0, index=data.index, dtype=int)
        
        # Long: histogram positive AND increasing for N periods
        long_condition = (histogram > 0) & (increasing_streak == momentum_periods)
        # Short: histogram negative AND decreasing for N periods
        short_condition = (histogram < 0) & (decreasing_streak == momentum_periods)
        
        signals[long_condition] = 1
        signals[short_condition] = -1
        
        self._signals = signals
        return signals


class MACDZeroCrossStrategy(BaseStrategy):
    """
    MACD Zero Line Cross Strategy.
    
    Trades based on MACD crossing the zero line:
    - Long when MACD crosses above zero
    - Short when MACD crosses below zero
    
    Stronger confirmation than signal line crosses.
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "fast_period": 12,
            "slow_period": 26,
            "price_column": "close",
        }
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "fast_period": [8, 10, 12, 15],
            "slow_period": [20, 26, 30, 35],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate signals based on MACD zero line crosses."""
        validate_data(data, self.get_required_columns())
        
        fast = self.params["fast_period"]
        slow = self.params["slow_period"]
        price_col = self.params.get("price_column", "close")
        
        prices = data[price_col]
        
        # Calculate MACD
        fast_ema = prices.ewm(span=fast, adjust=False).mean()
        slow_ema = prices.ewm(span=slow, adjust=False).mean()
        macd_line = fast_ema - slow_ema
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "fast_ema": fast_ema,
            "slow_ema": slow_ema,
            "macd": macd_line,
        }, index=data.index)
        
        # Generate signals
        signals = pd.Series(0, index=data.index, dtype=int)
        
        signals[macd_line > 0] = 1
        signals[macd_line < 0] = -1
        
        # Clear warmup
        signals.iloc[:slow] = 0
        
        self._signals = signals
        return signals


