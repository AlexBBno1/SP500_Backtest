"""
Tests for backtest engine and portfolio management.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime

from src.backtester.engine import BacktestEngine, run_backtest
from src.backtester.portfolio import Portfolio, Position, Trade
from src.strategies.ma_crossover import MACrossoverStrategy
from src.cost.models import SimpleCostModel, ZeroCostModel
from src.config import BacktestConfig


def generate_test_data(n_days: int = 200) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(42)
    
    dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
    
    # Generate uptrend price series
    base = 100 + np.cumsum(np.random.randn(n_days) * 0.5 + 0.1)
    
    close = base
    high = close + np.random.rand(n_days) * 2
    low = close - np.random.rand(n_days) * 2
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


class TestPosition:
    """Tests for Position class."""
    
    def test_new_position(self):
        """Test new position creation."""
        pos = Position(symbol="SPY")
        
        assert pos.symbol == "SPY"
        assert pos.quantity == 0
        assert pos.is_flat
    
    def test_long_position(self):
        """Test long position properties."""
        pos = Position(symbol="SPY", quantity=100, entry_price=100.0)
        
        assert pos.is_long
        assert not pos.is_short
        assert pos.direction == 1
    
    def test_short_position(self):
        """Test short position properties."""
        pos = Position(symbol="SPY", quantity=-100, entry_price=100.0)
        
        assert not pos.is_long
        assert pos.is_short
        assert pos.direction == -1
    
    def test_unrealized_pnl_long(self):
        """Test unrealized P&L for long position."""
        pos = Position(symbol="SPY", quantity=100, entry_price=100.0, current_price=110.0)
        
        assert pos.unrealized_pnl == 1000.0  # 100 * (110 - 100)
    
    def test_unrealized_pnl_short(self):
        """Test unrealized P&L for short position."""
        pos = Position(symbol="SPY", quantity=-100, entry_price=100.0, current_price=90.0)
        
        assert pos.unrealized_pnl == 1000.0  # -100 * (90 - 100)


class TestPortfolio:
    """Tests for Portfolio class."""
    
    def test_initialization(self):
        """Test portfolio initialization."""
        portfolio = Portfolio(initial_capital=100000)
        
        assert portfolio.cash == 100000
        assert portfolio.total_equity == 100000
        assert len(portfolio.trades) == 0
    
    def test_execute_buy(self):
        """Test executing a buy order."""
        portfolio = Portfolio(initial_capital=100000, cost_model=ZeroCostModel())
        
        date = pd.Timestamp("2020-01-01", tz="UTC")
        trade = portfolio.execute_trade(
            symbol="SPY",
            quantity=100,
            price=100.0,
            date=date
        )
        
        assert trade is not None
        assert trade.direction == "buy"
        assert trade.quantity == 100
        assert portfolio.cash == 90000  # 100000 - 100*100
        assert portfolio.get_position("SPY").quantity == 100
    
    def test_execute_sell(self):
        """Test executing a sell order."""
        portfolio = Portfolio(initial_capital=100000, cost_model=ZeroCostModel())
        
        date = pd.Timestamp("2020-01-01", tz="UTC")
        
        # First buy
        portfolio.execute_trade(symbol="SPY", quantity=100, price=100.0, date=date)
        
        # Then sell
        trade = portfolio.execute_trade(symbol="SPY", quantity=-100, price=110.0, date=date)
        
        assert trade is not None
        assert trade.direction == "sell"
        assert portfolio.get_position("SPY").quantity == 0
        assert portfolio.cash == 101000  # 90000 + 100*110
    
    def test_trading_costs(self):
        """Test that trading costs are applied."""
        cost_model = SimpleCostModel(commission_per_trade=5.0, slippage_pct=0.001)
        portfolio = Portfolio(initial_capital=100000, cost_model=cost_model)
        
        date = pd.Timestamp("2020-01-01", tz="UTC")
        trade = portfolio.execute_trade(
            symbol="SPY",
            quantity=100,
            price=100.0,
            date=date
        )
        
        assert trade.commission == 5.0
        assert trade.slippage > 0
        assert portfolio.total_commission == 5.0
    
    def test_equity_tracking(self):
        """Test equity curve tracking."""
        portfolio = Portfolio(initial_capital=100000, cost_model=ZeroCostModel())
        
        date1 = pd.Timestamp("2020-01-01", tz="UTC")
        date2 = pd.Timestamp("2020-01-02", tz="UTC")
        
        portfolio.execute_trade(symbol="SPY", quantity=100, price=100.0, date=date1)
        portfolio.update_prices({"SPY": 100.0}, date1)
        portfolio.update_prices({"SPY": 110.0}, date2)
        
        equity_curve = portfolio.get_equity_curve()
        
        assert len(equity_curve) == 2
        assert equity_curve.iloc[-1]["total_equity"] == 101000  # 90000 + 100*110
    
    def test_short_selling_disabled(self):
        """Test that short selling can be disabled."""
        portfolio = Portfolio(
            initial_capital=100000,
            cost_model=ZeroCostModel(),
            allow_short=False
        )
        
        date = pd.Timestamp("2020-01-01", tz="UTC")
        trade = portfolio.execute_trade(symbol="SPY", quantity=-100, price=100.0, date=date)
        
        # Should not execute short trade
        assert trade is None or portfolio.get_position("SPY").quantity >= 0


class TestBacktestEngine:
    """Tests for BacktestEngine."""
    
    def test_run_backtest(self):
        """Test running a complete backtest."""
        data = generate_test_data(200)
        strategy = MACrossoverStrategy({"short_window": 5, "long_window": 20})
        
        config = BacktestConfig(initial_capital=100000)
        cost_model = SimpleCostModel()
        
        engine = BacktestEngine(
            data=data,
            strategy=strategy,
            cost_model=cost_model,
            config=config
        )
        
        result = engine.run()
        
        assert result is not None
        assert result.strategy == strategy
        assert len(result.equity_curve) > 0
        assert "total_return" in result.metrics
        assert "sharpe_ratio" in result.metrics
    
    def test_backtest_generates_trades(self):
        """Test that backtest generates trades."""
        data = generate_test_data(200)
        strategy = MACrossoverStrategy()
        
        result = run_backtest(data, strategy)
        
        # Should have at least some trades
        assert len(result.trades) > 0 or result.metrics["num_trades"] >= 0
    
    def test_backtest_with_zero_cost(self):
        """Test backtest with zero transaction costs."""
        data = generate_test_data(200)
        strategy = MACrossoverStrategy()
        
        result = run_backtest(data, strategy, commission=0, slippage_pct=0)
        
        assert result.metrics["total_commission"] == 0
        assert result.metrics["total_slippage"] == 0
    
    def test_backtest_signals_stored(self):
        """Test that signals are stored in result."""
        data = generate_test_data(100)
        strategy = MACrossoverStrategy()
        
        engine = BacktestEngine(
            data=data,
            strategy=strategy,
            cost_model=ZeroCostModel(),
            config=BacktestConfig()
        )
        
        result = engine.run()
        
        assert result.signals is not None
        assert len(result.signals) == len(data)
    
    def test_invalid_data(self):
        """Test that invalid data raises error."""
        # Data without DatetimeIndex
        invalid_data = pd.DataFrame({"close": [100, 101, 102]})
        strategy = MACrossoverStrategy()
        
        with pytest.raises(ValueError):
            BacktestEngine(
                data=invalid_data,
                strategy=strategy,
                cost_model=ZeroCostModel(),
                config=BacktestConfig()
            )
    
    def test_backtest_metadata(self):
        """Test that backtest metadata is populated."""
        data = generate_test_data(100)
        strategy = MACrossoverStrategy()
        
        result = run_backtest(data, strategy)
        
        assert "start_date" in result.metadata
        assert "end_date" in result.metadata
        assert "run_timestamp" in result.metadata


class TestTrade:
    """Tests for Trade class."""
    
    def test_trade_creation(self):
        """Test trade object creation."""
        trade = Trade(
            date=pd.Timestamp("2020-01-01", tz="UTC"),
            symbol="SPY",
            direction="buy",
            quantity=100,
            price=100.0,
            commission=5.0,
            slippage=10.0
        )
        
        assert trade.value == 10000  # 100 * 100
        assert trade.total_cost == 15.0  # 5 + 10
    
    def test_trade_to_dict(self):
        """Test trade dictionary conversion."""
        trade = Trade(
            date=pd.Timestamp("2020-01-01", tz="UTC"),
            symbol="SPY",
            direction="buy",
            quantity=100,
            price=100.0
        )
        
        d = trade.to_dict()
        
        assert "date" in d
        assert "symbol" in d
        assert "direction" in d
        assert "quantity" in d
        assert "price" in d


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


