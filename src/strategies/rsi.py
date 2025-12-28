"""
RSI (Relative Strength Index) Strategy.

Mean-reversion strategy based on the RSI oscillator.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np

from .base import BaseStrategy, validate_data


class RSIStrategy(BaseStrategy):
    """
    RSI (Relative Strength Index) Strategy.
    
    Classic mean-reversion approach:
    - Long when RSI drops below oversold level (expecting bounce)
    - Short when RSI rises above overbought level (expecting pullback)
    - Exit (flat) when RSI returns to neutral zone
    
    Parameters:
        rsi_period: Period for RSI calculation
        oversold: RSI level considered oversold (buy signal)
        overbought: RSI level considered overbought (sell signal)
        exit_oversold: RSI level to exit long positions
        exit_overbought: RSI level to exit short positions
        price_column: Column to use for calculation
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "rsi_period": 14,
            "oversold": 30,
            "overbought": 70,
            "exit_oversold": 50,
            "exit_overbought": 50,
            "price_column": "close",
        }
    
    def validate_params(self):
        """Validate strategy parameters."""
        period = self.params.get("rsi_period", 14)
        oversold = self.params.get("oversold", 30)
        overbought = self.params.get("overbought", 70)
        
        if period <= 1:
            raise ValueError("rsi_period must be greater than 1")
        if not (0 < oversold < overbought < 100):
            raise ValueError("Must satisfy: 0 < oversold < overbought < 100")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Return parameter grid for optimization."""
        return {
            "rsi_period": [7, 14, 21, 28],
            "oversold": [20, 25, 30, 35],
            "overbought": [65, 70, 75, 80],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on RSI.
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            Series of signals (1, -1, 0)
        """
        validate_data(data, self.get_required_columns())
        
        period = self.params["rsi_period"]
        oversold = self.params["oversold"]
        overbought = self.params["overbought"]
        exit_oversold = self.params.get("exit_oversold", 50)
        exit_overbought = self.params.get("exit_overbought", 50)
        price_col = self.params.get("price_column", "close")
        
        prices = data[price_col]
        
        # Calculate RSI
        rsi = self._calculate_rsi(prices, period)
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "rsi": rsi,
        }, index=data.index)
        
        # Generate signals with state tracking
        signals = pd.Series(0, index=data.index, dtype=int)
        position = 0  # Current position state
        
        for i in range(len(data)):
            if pd.isna(rsi.iloc[i]):
                signals.iloc[i] = 0
                continue
            
            current_rsi = rsi.iloc[i]
            
            if position == 0:  # Flat
                if current_rsi < oversold:
                    position = 1  # Enter long
                elif current_rsi > overbought:
                    position = -1  # Enter short
            elif position == 1:  # Long
                if current_rsi > exit_oversold:
                    position = 0  # Exit long
                elif current_rsi > overbought:
                    position = -1  # Flip to short
            elif position == -1:  # Short
                if current_rsi < exit_overbought:
                    position = 0  # Exit short
                elif current_rsi < oversold:
                    position = 1  # Flip to long
            
            signals.iloc[i] = position
        
        self._signals = signals
        return signals
    
    def _calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """
        Calculate RSI indicator.
        
        RSI = 100 - (100 / (1 + RS))
        RS = Average Gain / Average Loss
        """
        # Calculate price changes
        delta = prices.diff()
        
        # Separate gains and losses
        gains = delta.where(delta > 0, 0)
        losses = (-delta).where(delta < 0, 0)
        
        # Calculate average gains and losses (Wilder's smoothing)
        avg_gain = gains.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        avg_loss = losses.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        
        # Calculate RS and RSI
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        # Handle edge cases
        rsi = rsi.replace([np.inf, -np.inf], np.nan)
        
        return rsi


class RSIMomentumStrategy(BaseStrategy):
    """
    RSI Momentum Strategy.
    
    Trend-following variant of RSI:
    - Long when RSI crosses above midpoint (50) from below
    - Short when RSI crosses below midpoint (50) from above
    
    This treats RSI as a momentum indicator rather than mean-reversion.
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "rsi_period": 14,
            "threshold": 50,
            "buffer": 5,  # Buffer zone to reduce whipsaws
            "price_column": "close",
        }
    
    def validate_params(self):
        period = self.params.get("rsi_period", 14)
        threshold = self.params.get("threshold", 50)
        buffer = self.params.get("buffer", 5)
        
        if period <= 1:
            raise ValueError("rsi_period must be greater than 1")
        if not (0 < threshold < 100):
            raise ValueError("threshold must be between 0 and 100")
        if buffer < 0:
            raise ValueError("buffer must be non-negative")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "rsi_period": [7, 14, 21],
            "threshold": [45, 50, 55],
            "buffer": [0, 3, 5, 7],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate momentum-based RSI signals."""
        validate_data(data, self.get_required_columns())
        
        period = self.params["rsi_period"]
        threshold = self.params["threshold"]
        buffer = self.params.get("buffer", 5)
        price_col = self.params.get("price_column", "close")
        
        prices = data[price_col]
        
        # Calculate RSI
        delta = prices.diff()
        gains = delta.where(delta > 0, 0)
        losses = (-delta).where(delta < 0, 0)
        
        avg_gain = gains.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        avg_loss = losses.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.replace([np.inf, -np.inf], np.nan)
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "rsi": rsi,
        }, index=data.index)
        
        # Generate signals with buffer zone
        signals = pd.Series(0, index=data.index, dtype=int)
        
        # Long zone: RSI > threshold + buffer
        # Short zone: RSI < threshold - buffer
        signals[rsi > (threshold + buffer)] = 1
        signals[rsi < (threshold - buffer)] = -1
        
        self._signals = signals
        return signals


