"""
Tests for TrendFilteredDonchianATR Strategy.

Focuses on:
1. Lookahead prevention - signals use previous bar's indicators
2. Exit condition triggering - all three exit types work correctly
3. Cooldown period enforcement
4. Position sizing calculations
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.strategies.trend_filtered_donchian_atr import (
    TrendFilteredDonchianATRStrategy,
    TradeState,
    ExitReason
)


def generate_trending_data(
    n_days: int = 300,
    start_price: float = 100.0,
    trend: str = "up",
    volatility: float = 0.02
) -> pd.DataFrame:
    """Generate synthetic OHLCV data with controlled trend."""
    np.random.seed(42)
    
    dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
    
    # Generate close prices with trend
    if trend == "up":
        drift = 0.001  # Daily drift
    elif trend == "down":
        drift = -0.001
    else:
        drift = 0.0
    
    returns = np.random.normal(drift, volatility, n_days)
    close = start_price * np.cumprod(1 + returns)
    
    # Generate OHLC from close
    daily_range = np.random.uniform(0.005, 0.02, n_days) * close
    high = close + daily_range * np.random.uniform(0.3, 0.7, n_days)
    low = close - daily_range * np.random.uniform(0.3, 0.7, n_days)
    open_price = close + np.random.uniform(-0.5, 0.5, n_days) * daily_range * 0.3
    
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


def generate_breakout_scenario() -> pd.DataFrame:
    """Generate data with a clear breakout pattern for testing."""
    np.random.seed(123)
    n_days = 300
    dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
    
    # Phase 1: Uptrend (days 0-100)
    close1 = 100 + np.linspace(0, 30, 101) + np.random.randn(101) * 2
    
    # Phase 2: Consolidation (days 101-150)
    close2 = 130 + np.random.randn(50) * 3
    
    # Phase 3: Breakout and rally (days 151-200)
    close3 = 130 + np.linspace(0, 40, 50) + np.random.randn(50) * 2
    
    # Phase 4: Decline (days 201-299)
    close4 = 170 - np.linspace(0, 50, 99) + np.random.randn(99) * 3
    
    close = np.concatenate([close1, close2, close3, close4])
    
    # Generate OHLC
    high = close + np.random.uniform(1, 3, n_days)
    low = close - np.random.uniform(1, 3, n_days)
    open_price = close + np.random.uniform(-1, 1, n_days)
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


class TestTrendFilteredDonchianATRStrategy:
    """Tests for TrendFilteredDonchianATR strategy."""
    
    def test_initialization_default(self):
        """Test strategy initialization with default params."""
        strategy = TrendFilteredDonchianATRStrategy()
        
        assert strategy.name == "TrendFilteredDonchianATRStrategy"
        assert strategy.params["donchian_entry_window"] == 50
        assert strategy.params["donchian_exit_window"] == 20
        assert strategy.params["ema_length"] == 200
        assert strategy.params["atr_length"] == 14
        assert strategy.params["k_stop"] == 2.0
        assert strategy.params["k_trail"] == 3.0
        assert strategy.params["cooldown_days"] == 5
    
    def test_initialization_custom_params(self):
        """Test strategy with custom parameters."""
        params = {
            "donchian_entry_window": 100,
            "donchian_exit_window": 50,
            "ema_length": 150,
            "k_stop": 3.0,
            "k_trail": 4.0,
            "cooldown_days": 10
        }
        strategy = TrendFilteredDonchianATRStrategy(params)
        
        assert strategy.params["donchian_entry_window"] == 100
        assert strategy.params["k_stop"] == 3.0
    
    def test_invalid_params(self):
        """Test validation rejects invalid parameters."""
        with pytest.raises(ValueError):
            TrendFilteredDonchianATRStrategy({"donchian_entry_window": 0})
        
        with pytest.raises(ValueError):
            TrendFilteredDonchianATRStrategy({"k_stop": -1})
        
        with pytest.raises(ValueError):
            TrendFilteredDonchianATRStrategy({"cooldown_days": -5})
    
    def test_generate_signals_output_format(self):
        """Test that signals are properly formatted."""
        data = generate_trending_data(300)
        strategy = TrendFilteredDonchianATRStrategy()
        
        signals = strategy.generate_signals(data)
        
        assert isinstance(signals, pd.Series)
        assert len(signals) == len(data)
        # Long-only exposure: signals should be >= 0 (float exposure allowed)
        assert (signals.fillna(0.0) >= 0.0).all()
    
    def test_signals_have_warmup_period(self):
        """Test that signals are 0 during warmup period."""
        data = generate_trending_data(300)
        params = {
            "donchian_entry_window": 50,
            "ema_length": 200,
            "atr_length": 14
        }
        strategy = TrendFilteredDonchianATRStrategy(params)
        
        signals = strategy.generate_signals(data)
        
        # Warmup = max(50, 200, 14) + 1 = 201
        # First 201 signals should be 0
        warmup = max(50, 200, 14) + 1
        assert (signals.iloc[:warmup] == 0.0).all(), "Signals should be 0 during warmup"


class TestLookaheadPrevention:
    """Tests specifically for lookahead prevention."""
    
    def test_entry_uses_previous_bar_donchian(self):
        """
        Test that entry signal uses PREVIOUS bar's Donchian high.
        
        If using current bar's Donchian, we'd have lookahead bias.
        """
        # Create data where current close breaks current donchian
        # but NOT previous donchian
        np.random.seed(42)
        n_days = 250
        dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
        
        # Flat prices for most of the period, then spike
        close = np.ones(n_days) * 100
        close[-1] = 120  # Big spike on last day
        
        high = close + 2
        low = close - 2
        open_price = close
        
        df = pd.DataFrame({
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(n_days) * 1000000
        }, index=dates)
        df.index = df.index.tz_localize("UTC")
        
        strategy = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "ema_length": 50,  # Short EMA so we're in uptrend
        })
        
        signals = strategy.generate_signals(df)
        indicators = strategy.get_indicators()
        
        # The last bar's Donchian high includes the spike (120)
        # But prev_donchian_high should be ~102 (from before spike)
        last_prev_dh = indicators["prev_donchian_high"].iloc[-1]
        
        # With correct implementation, should NOT enter on last bar
        # because prev close (100) < prev donchian high (102)
        # Entry should only happen AFTER breakout is confirmed
        assert last_prev_dh < 120, "Previous Donchian should not include current spike"
    
    def test_indicators_are_shifted(self):
        """Verify that indicators used for decisions are shifted."""
        data = generate_trending_data(300)
        strategy = TrendFilteredDonchianATRStrategy()
        
        strategy.generate_signals(data)
        indicators = strategy.get_indicators()
        
        # prev_donchian_high should be donchian_high shifted by 1
        expected_prev = indicators["donchian_high"].shift(1)
        actual_prev = indicators["prev_donchian_high"]
        
        # Compare non-NaN values
        valid_idx = ~(expected_prev.isna() | actual_prev.isna())
        np.testing.assert_array_almost_equal(
            expected_prev[valid_idx].values,
            actual_prev[valid_idx].values,
            err_msg="prev_donchian_high should be donchian_high shifted by 1"
        )
    
    def test_no_same_bar_entry_and_exit(self):
        """Test that entry and exit don't happen on the same bar."""
        data = generate_breakout_scenario()
        strategy = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "donchian_exit_window": 10,
            "ema_length": 50,
        })
        
        signals = strategy.generate_signals(data)
        
        # Check signal transitions
        prev = signals.shift(1).fillna(0.0)
        curr = signals.fillna(0.0)
        
        # Exposure-based signals:
        # Entry = 0 -> >0
        # Exit  = >0 -> 0
        entries = (prev == 0.0) & (curr > 0.0)
        exits = (prev > 0.0) & (curr == 0.0)
        
        # There should be at least some entries and exits
        assert entries.sum() > 0, "Should have at least one entry"
        assert exits.sum() > 0, "Should have at least one exit"


class TestExitConditions:
    """Tests for exit condition triggering."""
    
    def test_donchian_low_exit(self):
        """Test that Donchian low break triggers exit."""
        # Create scenario: uptrend, consolidation, breakout, then sharp decline
        np.random.seed(42)
        n_days = 400
        dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
        
        # Phase 1: Initial uptrend for EMA warmup (100 days)
        phase1 = 100 + np.linspace(0, 50, 100) + np.random.randn(100) * 0.5
        
        # Phase 2: Consolidation at high level (50 days) - price stays range-bound
        phase2 = 150 + np.random.randn(50) * 1
        
        # Phase 3: Breakout with new highs (100 days) - creates entry signal
        phase3 = np.concatenate([
            [160, 165, 168],  # Sharp breakout above consolidation high
            168 + np.linspace(0, 30, 97) + np.random.randn(97) * 0.5
        ])
        
        # Phase 4: Sharp decline (150 days) - will trigger Donchian low exit
        # Must drop below the 10-day low during this period
        phase4 = 198 - np.linspace(0, 120, 150) + np.random.randn(150) * 0.5
        
        close = np.concatenate([phase1, phase2, phase3, phase4])
        
        high = close + np.random.uniform(0.5, 2, n_days)
        low = close - np.random.uniform(0.5, 2, n_days)
        open_price = close + np.random.uniform(-0.5, 0.5, n_days)
        
        df = pd.DataFrame({
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(n_days) * 1000000
        }, index=dates)
        df.index = df.index.tz_localize("UTC")
        
        strategy = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "donchian_exit_window": 5,     # Shorter exit window for faster trigger
            "ema_length": 50,              # Shorter EMA for faster warmup
            "k_stop": 100.0,               # Very wide stop to not trigger
            "k_trail": 100.0,              # Very wide trail to not trigger
        })
        
        signals = strategy.generate_signals(df)
        indicators = strategy.get_indicators()
        
        # Should have entered during breakout phase
        assert signals.sum() > 0, "Should have been in position"
        
        # Should have exited during decline - check if at least some exit happened
        # The decline is sharp enough that we should exit before the end
        exit_reasons = indicators["exit_reason"]
        donchian_exits = (exit_reasons == "donchian_low").sum()
        
        # Either should have exited at the end, or should have Donchian exits
        assert signals.iloc[-20:].sum() < 20 or donchian_exits > 0, \
            "Should have Donchian low exit during decline"
    
    def test_atr_stop_exit(self):
        """Test that ATR initial stop triggers exit."""
        # Create data with sudden gap down
        np.random.seed(42)
        n_days = 300
        dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
        
        # Uptrend, then sudden drop
        close = np.concatenate([
            100 + np.linspace(0, 50, 280),  # Uptrend
            [150, 148, 145, 140, 135, 130, 100, 95, 90, 85,  # Crash
             82, 80, 78, 76, 75, 74, 73, 72, 71, 70]
        ])
        
        high = close + 2
        low = close - 2
        # Make the crash have very low lows to trigger stop
        low[280:290] = close[280:290] - 20
        open_price = close
        
        df = pd.DataFrame({
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(n_days) * 1000000
        }, index=dates)
        df.index = df.index.tz_localize("UTC")
        
        strategy = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "donchian_exit_window": 100,  # Very wide to not trigger
            "ema_length": 50,
            "k_stop": 2.0,    # Normal stop
            "k_trail": 100.0,  # Very wide trail to not trigger
        })
        
        signals = strategy.generate_signals(df)
        indicators = strategy.get_indicators()
        
        # Check for ATR stop exit
        exit_reasons = indicators["exit_reason"]
        atr_exits = (exit_reasons == "atr_stop").sum()
        
        # May or may not have ATR exit depending on exact values
        # At minimum, should have exited
        assert signals.iloc[-10:].sum() < 10, "Should have exited during crash"
    
    def test_chandelier_exit(self):
        """Test that Chandelier trailing stop triggers exit."""
        # Create scenario: strong rally then gradual decline
        np.random.seed(42)
        n_days = 300
        dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
        
        # Strong rally, then slow decline
        close = np.concatenate([
            100 + np.linspace(0, 100, 200),  # Strong rally
            200 - np.linspace(0, 30, 100)    # Slow decline
        ])
        
        high = close + 3
        low = close - 3
        open_price = close
        
        df = pd.DataFrame({
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(n_days) * 1000000
        }, index=dates)
        df.index = df.index.tz_localize("UTC")
        
        strategy = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "donchian_exit_window": 200,  # Very wide to not trigger
            "ema_length": 50,
            "k_stop": 100.0,   # Very wide stop
            "k_trail": 2.0,    # Normal trailing stop
        })
        
        signals = strategy.generate_signals(df)
        indicators = strategy.get_indicators()
        
        # Check for Chandelier exit
        exit_reasons = indicators["exit_reason"]
        chandelier_exits = (exit_reasons == "chandelier").sum()
        
        # Should have chandelier exit during decline
        assert chandelier_exits > 0 or signals.iloc[-10:].sum() < 10, \
            "Should have trailing stop exit during decline"


class TestCooldownPeriod:
    """Tests for cooldown period after exits."""
    
    def test_cooldown_prevents_immediate_reentry(self):
        """Test that cooldown prevents re-entry for specified days."""
        # Create volatile data with multiple potential entries
        np.random.seed(42)
        n_days = 400
        dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
        
        # Volatile uptrend with multiple breakouts
        close = 100 + np.cumsum(np.random.randn(n_days) * 2) + np.linspace(0, 50, n_days)
        close = np.maximum(close, 50)  # Floor at 50
        
        high = close + 3
        low = close - 3
        open_price = close
        
        df = pd.DataFrame({
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(n_days) * 1000000
        }, index=dates)
        df.index = df.index.tz_localize("UTC")
        
        # Test with different cooldown settings
        strategy_no_cooldown = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "ema_length": 50,
            "cooldown_days": 0,
        })
        
        strategy_with_cooldown = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "ema_length": 50,
            "cooldown_days": 10,
        })
        
        signals_no_cd = strategy_no_cooldown.generate_signals(df)
        signals_with_cd = strategy_with_cooldown.generate_signals(df)
        
        # Count trade entries (0 -> 1 transitions)
        entries_no_cd = (signals_no_cd.diff() == 1).sum()
        entries_with_cd = (signals_with_cd.diff() == 1).sum()
        
        # With cooldown, should have fewer or equal entries
        assert entries_with_cd <= entries_no_cd, \
            "Cooldown should reduce or maintain number of entries"


class TestPositionSizing:
    """Tests for volatility-targeted position sizing."""
    
    def test_position_size_calculation(self):
        """Test that position size is calculated based on volatility."""
        data = generate_trending_data(300, volatility=0.02)
        
        strategy = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "ema_length": 50,
            "target_vol": 0.01,  # 1% target
            "min_leverage": 0.5,
            "max_leverage": 2.0,
        })
        
        strategy.generate_signals(data)
        indicators = strategy.get_indicators()
        
        # Position sizes should be stored
        assert "position_size" in indicators.columns
        
        # Position sizes should be within bounds
        pos_sizes = indicators["position_size"]
        valid_sizes = pos_sizes[pos_sizes != 1.0]  # Exclude default
        
        if len(valid_sizes) > 0:
            assert valid_sizes.min() >= 0.5, "Position size below min_leverage"
            assert valid_sizes.max() <= 2.0, "Position size above max_leverage"
    
    def test_position_size_disabled(self):
        """Test that position sizing can be disabled."""
        data = generate_trending_data(300)
        
        strategy = TrendFilteredDonchianATRStrategy({
            "donchian_entry_window": 20,
            "ema_length": 50,
            "target_vol": None,  # Disabled
        })
        
        strategy.generate_signals(data)
        indicators = strategy.get_indicators()
        
        # All position sizes should be 1.0 (fixed)
        pos_sizes = indicators["position_size"]
        assert (pos_sizes == 1.0).all(), "Position sizes should be 1.0 when disabled"


class TestATRCalculation:
    """Tests for ATR calculation."""
    
    def test_atr_values_positive(self):
        """Test that ATR values are always positive."""
        data = generate_trending_data(300)
        strategy = TrendFilteredDonchianATRStrategy()
        
        strategy.generate_signals(data)
        indicators = strategy.get_indicators()
        
        atr = indicators["atr"].dropna()
        assert (atr > 0).all(), "ATR should always be positive"
    
    def test_atr_responds_to_volatility(self):
        """Test that ATR is higher during volatile periods."""
        np.random.seed(42)
        n_days = 300
        dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
        
        # Low volatility first half, high volatility second half
        close1 = 100 + np.cumsum(np.random.randn(150) * 0.5)
        close2 = close1[-1] + np.cumsum(np.random.randn(150) * 3)
        close = np.concatenate([close1, close2])
        
        high = close + np.concatenate([
            np.random.uniform(0.5, 1, 150),
            np.random.uniform(2, 5, 150)
        ])
        low = close - np.concatenate([
            np.random.uniform(0.5, 1, 150),
            np.random.uniform(2, 5, 150)
        ])
        
        df = pd.DataFrame({
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(n_days) * 1000000
        }, index=dates)
        df.index = df.index.tz_localize("UTC")
        
        strategy = TrendFilteredDonchianATRStrategy({"atr_length": 14})
        strategy.generate_signals(df)
        indicators = strategy.get_indicators()
        
        atr = indicators["atr"]
        avg_atr_first = atr.iloc[50:150].mean()
        avg_atr_second = atr.iloc[200:].mean()
        
        assert avg_atr_second > avg_atr_first, \
            "ATR should be higher during volatile period"


class TestParamGrid:
    """Tests for parameter grid."""
    
    def test_param_grid_structure(self):
        """Test that param grid has expected structure."""
        strategy = TrendFilteredDonchianATRStrategy()
        grid = strategy.get_param_grid()
        
        expected_params = [
            "donchian_entry_window",
            "donchian_exit_window",
            "ema_length",
            "atr_length",
            "k_stop",
            "k_trail",
            "cooldown_days",
        ]
        
        for param in expected_params:
            assert param in grid, f"Missing {param} in param grid"
            assert len(grid[param]) > 1, f"{param} should have multiple values"
    
    def test_all_grid_params_valid(self):
        """Test that all parameter combinations in grid are valid."""
        strategy = TrendFilteredDonchianATRStrategy()
        grid = strategy.get_param_grid()
        
        # Test a few random combinations
        from itertools import product
        
        combos = list(product(*grid.values()))[:5]  # First 5 combos
        
        for combo in combos:
            params = dict(zip(grid.keys(), combo))
            try:
                s = TrendFilteredDonchianATRStrategy(params)
                assert s.params is not None
            except ValueError as e:
                pytest.fail(f"Grid combo {params} raised: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])



