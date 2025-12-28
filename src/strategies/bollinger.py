"""
Bollinger Bands Strategy.

Mean-reversion and breakout strategies using Bollinger Bands.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np

from .base import BaseStrategy, validate_data


class BollingerBandsStrategy(BaseStrategy):
    """
    Bollinger Bands Mean Reversion Strategy.
    
    Mean-reversion approach:
    - Long when price touches/crosses lower band (oversold)
    - Short when price touches/crosses upper band (overbought)
    - Exit when price returns to middle band (MA)
    
    Parameters:
        period: Period for moving average and std calculation
        num_std: Number of standard deviations for bands
        price_column: Column to use for calculation
        entry_type: 'touch' or 'cross' for entry conditions
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "period": 20,
            "num_std": 2.0,
            "price_column": "close",
            "entry_type": "touch",  # 'touch' or 'cross'
        }
    
    def validate_params(self):
        """Validate strategy parameters."""
        period = self.params.get("period", 20)
        num_std = self.params.get("num_std", 2.0)
        entry_type = self.params.get("entry_type", "touch")
        
        if period <= 1:
            raise ValueError("period must be greater than 1")
        if num_std <= 0:
            raise ValueError("num_std must be positive")
        if entry_type not in ["touch", "cross"]:
            raise ValueError("entry_type must be 'touch' or 'cross'")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Return parameter grid for optimization."""
        return {
            "period": [10, 15, 20, 25, 30],
            "num_std": [1.5, 2.0, 2.5, 3.0],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on Bollinger Bands.
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            Series of signals (1, -1, 0)
        """
        validate_data(data, self.get_required_columns())
        
        period = self.params["period"]
        num_std = self.params["num_std"]
        price_col = self.params.get("price_column", "close")
        entry_type = self.params.get("entry_type", "touch")
        
        prices = data[price_col]
        
        # Calculate Bollinger Bands
        middle_band = prices.rolling(window=period).mean()
        rolling_std = prices.rolling(window=period).std()
        upper_band = middle_band + (num_std * rolling_std)
        lower_band = middle_band - (num_std * rolling_std)
        
        # Calculate %B (where price is relative to bands)
        percent_b = (prices - lower_band) / (upper_band - lower_band)
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "middle_band": middle_band,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "percent_b": percent_b,
            "bandwidth": (upper_band - lower_band) / middle_band,
        }, index=data.index)
        
        # Generate signals with state tracking
        signals = pd.Series(0, index=data.index, dtype=int)
        position = 0
        
        for i in range(period, len(data)):
            current_price = prices.iloc[i]
            current_upper = upper_band.iloc[i]
            current_lower = lower_band.iloc[i]
            current_middle = middle_band.iloc[i]
            
            if pd.isna(current_upper):
                continue
            
            if entry_type == "cross":
                # Cross requires price to fully cross the band
                if position == 0:
                    if current_price < current_lower:
                        position = 1  # Long
                    elif current_price > current_upper:
                        position = -1  # Short
                elif position == 1:
                    if current_price >= current_middle:
                        position = 0  # Exit
                    elif current_price > current_upper:
                        position = -1  # Flip
                elif position == -1:
                    if current_price <= current_middle:
                        position = 0  # Exit
                    elif current_price < current_lower:
                        position = 1  # Flip
            else:  # touch
                # Touch just requires reaching the band
                if position == 0:
                    if current_price <= current_lower:
                        position = 1
                    elif current_price >= current_upper:
                        position = -1
                elif position == 1:
                    if current_price >= current_middle:
                        position = 0
                elif position == -1:
                    if current_price <= current_middle:
                        position = 0
            
            signals.iloc[i] = position
        
        self._signals = signals
        return signals


class BollingerBreakoutStrategy(BaseStrategy):
    """
    Bollinger Bands Breakout Strategy.
    
    Trend-following approach (opposite of mean reversion):
    - Long when price breaks above upper band (momentum breakout)
    - Short when price breaks below lower band (breakdown)
    - Exit on opposite band touch or return to middle
    
    Works better in trending markets.
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "period": 20,
            "num_std": 2.0,
            "confirmation_periods": 1,  # Price must stay beyond band for N periods
            "price_column": "close",
        }
    
    def validate_params(self):
        period = self.params.get("period", 20)
        num_std = self.params.get("num_std", 2.0)
        
        if period <= 1:
            raise ValueError("period must be greater than 1")
        if num_std <= 0:
            raise ValueError("num_std must be positive")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "period": [15, 20, 25, 30],
            "num_std": [1.5, 2.0, 2.5],
            "confirmation_periods": [1, 2, 3],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate breakout signals based on Bollinger Bands."""
        validate_data(data, self.get_required_columns())
        
        period = self.params["period"]
        num_std = self.params["num_std"]
        confirmation = self.params.get("confirmation_periods", 1)
        price_col = self.params.get("price_column", "close")
        
        prices = data[price_col]
        
        # Calculate Bollinger Bands
        middle_band = prices.rolling(window=period).mean()
        rolling_std = prices.rolling(window=period).std()
        upper_band = middle_band + (num_std * rolling_std)
        lower_band = middle_band - (num_std * rolling_std)
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "middle_band": middle_band,
            "upper_band": upper_band,
            "lower_band": lower_band,
        }, index=data.index)
        
        # Breakout conditions
        above_upper = (prices > upper_band).astype(int)
        below_lower = (prices < lower_band).astype(int)
        
        # Confirmation: must be above/below for N periods
        if confirmation > 1:
            confirmed_above = above_upper.rolling(confirmation).sum() == confirmation
            confirmed_below = below_lower.rolling(confirmation).sum() == confirmation
        else:
            confirmed_above = above_upper.astype(bool)
            confirmed_below = below_lower.astype(bool)
        
        # Generate signals
        signals = pd.Series(0, index=data.index, dtype=int)
        
        # Long on confirmed breakout above upper band
        signals[confirmed_above] = 1
        # Short on confirmed breakdown below lower band
        signals[confirmed_below] = -1
        
        # Clear warmup
        signals.iloc[:period + confirmation] = 0
        
        self._signals = signals
        return signals


class BollingerSqueezeStrategy(BaseStrategy):
    """
    Bollinger Bands Squeeze Strategy.
    
    Volatility-based strategy:
    - Identify low volatility periods (squeeze) when bandwidth is narrow
    - Trade the breakout direction when bands expand
    
    Bandwidth = (Upper - Lower) / Middle
    Squeeze = Bandwidth below threshold
    """
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            "period": 20,
            "num_std": 2.0,
            "squeeze_percentile": 20,  # Squeeze when bandwidth < 20th percentile
            "lookback": 100,  # Periods to calculate percentile
            "price_column": "close",
        }
    
    def validate_params(self):
        period = self.params.get("period", 20)
        squeeze_pct = self.params.get("squeeze_percentile", 20)
        
        if period <= 1:
            raise ValueError("period must be greater than 1")
        if not (0 < squeeze_pct < 100):
            raise ValueError("squeeze_percentile must be between 0 and 100")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        return {
            "period": [15, 20, 25],
            "num_std": [1.5, 2.0, 2.5],
            "squeeze_percentile": [10, 15, 20, 25],
        }
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Generate signals based on Bollinger squeeze and release."""
        validate_data(data, self.get_required_columns())
        
        period = self.params["period"]
        num_std = self.params["num_std"]
        squeeze_pct = self.params.get("squeeze_percentile", 20)
        lookback = self.params.get("lookback", 100)
        price_col = self.params.get("price_column", "close")
        
        prices = data[price_col]
        
        # Calculate Bollinger Bands
        middle_band = prices.rolling(window=period).mean()
        rolling_std = prices.rolling(window=period).std()
        upper_band = middle_band + (num_std * rolling_std)
        lower_band = middle_band - (num_std * rolling_std)
        
        # Calculate bandwidth
        bandwidth = (upper_band - lower_band) / middle_band
        
        # Calculate squeeze threshold (rolling percentile)
        def rolling_percentile(x, pct):
            return np.percentile(x.dropna(), pct) if len(x.dropna()) > 0 else np.nan
        
        squeeze_threshold = bandwidth.rolling(lookback).apply(
            lambda x: rolling_percentile(x, squeeze_pct), raw=False
        )
        
        # Identify squeeze and release
        is_squeeze = bandwidth < squeeze_threshold
        was_squeeze = is_squeeze.shift(1).fillna(False)
        squeeze_release = was_squeeze & ~is_squeeze
        
        # Store indicators
        self._indicators = pd.DataFrame({
            "price": prices,
            "middle_band": middle_band,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "bandwidth": bandwidth,
            "squeeze_threshold": squeeze_threshold,
            "is_squeeze": is_squeeze,
        }, index=data.index)
        
        # Generate signals
        signals = pd.Series(0, index=data.index, dtype=int)
        position = 0
        in_trade_from_squeeze = False
        
        for i in range(max(period, lookback), len(data)):
            price = prices.iloc[i]
            middle = middle_band.iloc[i]
            
            if squeeze_release.iloc[i]:
                # Determine breakout direction
                if price > middle:
                    position = 1
                else:
                    position = -1
                in_trade_from_squeeze = True
            elif in_trade_from_squeeze:
                # Exit when price crosses middle band in opposite direction
                if position == 1 and price < middle:
                    position = 0
                    in_trade_from_squeeze = False
                elif position == -1 and price > middle:
                    position = 0
                    in_trade_from_squeeze = False
            
            signals.iloc[i] = position
        
        self._signals = signals
        return signals


