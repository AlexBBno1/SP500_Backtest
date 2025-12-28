"""
Tests for trading strategies.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.strategies.base import BaseStrategy, Signal
from src.strategies.ma_crossover import MACrossoverStrategy, TripleMAStrategy
from src.strategies.rsi import RSIStrategy
from src.strategies.macd import MACDStrategy
from src.strategies.bollinger import BollingerBandsStrategy


def generate_test_data(n_days: int = 500, trend: str = "up") -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(42)
    
    dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
    
    # Generate price series
    if trend == "up":
        base_trend = np.linspace(100, 150, n_days)
    elif trend == "down":
        base_trend = np.linspace(150, 100, n_days)
    else:
        base_trend = np.ones(n_days) * 100
    
    noise = np.random.randn(n_days) * 2
    close = base_trend + noise
    
    # Generate OHLC
    daily_range = np.random.rand(n_days) * 3
    high = close + daily_range
    low = close - daily_range
    open_price = close + np.random.randn(n_days) * 0.5
    
    volume = np.random.randint(1000000, 5000000, n_days)
    
    df = pd.DataFrame({
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume
    }, index=dates)
    
    df.index = df.index.tz_localize("UTC")
    
    return df


class TestMACrossoverStrategy:
    """Tests for Moving Average Crossover Strategy."""
    
    def test_initialization(self):
        """Test strategy initialization with default params."""
        strategy = MACrossoverStrategy()
        
        assert strategy.name == "MACrossoverStrategy"
        assert strategy.params["short_window"] == 10
        assert strategy.params["long_window"] == 30
    
    def test_initialization_with_params(self):
        """Test strategy initialization with custom params."""
        params = {"short_window": 5, "long_window": 20, "ma_type": "ema"}
        strategy = MACrossoverStrategy(params)
        
        assert strategy.params["short_window"] == 5
        assert strategy.params["long_window"] == 20
        assert strategy.params["ma_type"] == "ema"
    
    def test_invalid_params(self):
        """Test validation of invalid parameters."""
        with pytest.raises(ValueError):
            MACrossoverStrategy({"short_window": 30, "long_window": 10})
    
    def test_generate_signals(self):
        """Test signal generation."""
        data = generate_test_data(200, trend="up")
        strategy = MACrossoverStrategy()
        
        signals = strategy.generate_signals(data)
        
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(data)
        assert set(signals.unique()).issubset({-1, 0, 1})
    
    def test_signals_warmup_period(self):
        """Test that signals are 0 during warmup period."""
        data = generate_test_data(100)
        params = {"short_window": 10, "long_window": 30}
        strategy = MACrossoverStrategy(params)
        
        signals = strategy.generate_signals(data)
        
        # First 29 signals should be 0 (warmup for 30-day MA)
        assert (signals.iloc[:29] == 0).all()
    
    def test_uptrend_produces_long_signals(self):
        """Test that uptrend data produces long signals."""
        data = generate_test_data(200, trend="up")
        strategy = MACrossoverStrategy()
        
        signals = strategy.generate_signals(data)
        
        # Should have more long signals than short in uptrend
        long_count = (signals == 1).sum()
        short_count = (signals == -1).sum()
        
        assert long_count > short_count
    
    def test_param_grid(self):
        """Test parameter grid generation."""
        strategy = MACrossoverStrategy()
        grid = strategy.get_param_grid()
        
        assert "short_window" in grid
        assert "long_window" in grid
        assert len(grid["short_window"]) > 0
        assert len(grid["long_window"]) > 0
    
    def test_indicators_stored(self):
        """Test that indicators are stored after signal generation."""
        data = generate_test_data(100)
        strategy = MACrossoverStrategy()
        
        strategy.generate_signals(data)
        indicators = strategy.get_indicators()
        
        assert indicators is not None
        assert "short_ma" in indicators.columns
        assert "long_ma" in indicators.columns


class TestRSIStrategy:
    """Tests for RSI Strategy."""
    
    def test_initialization(self):
        """Test default initialization."""
        strategy = RSIStrategy()
        
        assert strategy.params["rsi_period"] == 14
        assert strategy.params["oversold"] == 30
        assert strategy.params["overbought"] == 70
    
    def test_generate_signals(self):
        """Test signal generation."""
        data = generate_test_data(200)
        strategy = RSIStrategy()
        
        signals = strategy.generate_signals(data)
        
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(data)
        assert set(signals.unique()).issubset({-1, 0, 1})
    
    def test_rsi_calculation(self):
        """Test that RSI is calculated correctly."""
        data = generate_test_data(100)
        strategy = RSIStrategy()
        
        strategy.generate_signals(data)
        indicators = strategy.get_indicators()
        
        assert "rsi" in indicators.columns
        
        # RSI should be between 0 and 100
        rsi = indicators["rsi"].dropna()
        assert (rsi >= 0).all()
        assert (rsi <= 100).all()


class TestMACDStrategy:
    """Tests for MACD Strategy."""
    
    def test_initialization(self):
        """Test default initialization."""
        strategy = MACDStrategy()
        
        assert strategy.params["fast_period"] == 12
        assert strategy.params["slow_period"] == 26
        assert strategy.params["signal_period"] == 9
    
    def test_generate_signals(self):
        """Test signal generation."""
        data = generate_test_data(200)
        strategy = MACDStrategy()
        
        signals = strategy.generate_signals(data)
        
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(data)
    
    def test_macd_indicators(self):
        """Test MACD indicator calculation."""
        data = generate_test_data(100)
        strategy = MACDStrategy()
        
        strategy.generate_signals(data)
        indicators = strategy.get_indicators()
        
        assert "macd" in indicators.columns
        assert "signal" in indicators.columns
        assert "histogram" in indicators.columns


class TestBollingerBandsStrategy:
    """Tests for Bollinger Bands Strategy."""
    
    def test_initialization(self):
        """Test default initialization."""
        strategy = BollingerBandsStrategy()
        
        assert strategy.params["period"] == 20
        assert strategy.params["num_std"] == 2.0
    
    def test_generate_signals(self):
        """Test signal generation."""
        data = generate_test_data(200)
        strategy = BollingerBandsStrategy()
        
        signals = strategy.generate_signals(data)
        
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(data)
    
    def test_bollinger_indicators(self):
        """Test Bollinger Bands calculation."""
        data = generate_test_data(100)
        strategy = BollingerBandsStrategy()
        
        strategy.generate_signals(data)
        indicators = strategy.get_indicators()
        
        assert "upper_band" in indicators.columns
        assert "lower_band" in indicators.columns
        assert "middle_band" in indicators.columns
        
        # Upper band should always be above lower band
        upper = indicators["upper_band"].dropna()
        lower = indicators["lower_band"].dropna()
        assert (upper >= lower).all()


class TestBaseStrategy:
    """Tests for base strategy functionality."""
    
    def test_strategy_repr(self):
        """Test string representation."""
        strategy = MACrossoverStrategy({"short_window": 10, "long_window": 30})
        repr_str = repr(strategy)
        
        assert "MACrossoverStrategy" in repr_str
        assert "10" in repr_str
        assert "30" in repr_str
    
    def test_to_dict(self):
        """Test dictionary conversion."""
        strategy = MACrossoverStrategy()
        d = strategy.to_dict()
        
        assert "name" in d
        assert "params" in d
        assert d["name"] == "MACrossoverStrategy"
    
    def test_required_columns(self):
        """Test required columns list."""
        strategy = MACrossoverStrategy()
        required = strategy.get_required_columns()
        
        assert "close" in required


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


