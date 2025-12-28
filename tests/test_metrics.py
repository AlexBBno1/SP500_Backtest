"""
Tests for performance metrics calculation.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.evaluation.metrics import MetricsCalculator, BacktestMetrics, compare_periods


def generate_equity_curve(
    initial: float = 100000,
    n_days: int = 252,
    annual_return: float = 0.10,
    volatility: float = 0.15
) -> pd.DataFrame:
    """Generate synthetic equity curve for testing."""
    np.random.seed(42)
    
    dates = pd.date_range(start="2020-01-01", periods=n_days, freq="D")
    
    # Daily return parameters
    daily_return = annual_return / 252
    daily_vol = volatility / np.sqrt(252)
    
    # Generate returns
    returns = np.random.normal(daily_return, daily_vol, n_days)
    
    # Generate equity curve
    equity = initial * np.cumprod(1 + returns)
    
    df = pd.DataFrame({
        "total_equity": equity,
        "cash": equity * 0.1,  # 10% cash
        "positions_value": equity * 0.9,
    }, index=dates)
    
    df.index = df.index.tz_localize("UTC")
    
    return df


def generate_trades(n_trades: int = 50) -> pd.DataFrame:
    """Generate synthetic trade history for testing."""
    np.random.seed(42)
    
    trades = []
    date = datetime(2020, 1, 1)
    
    for i in range(n_trades):
        # Alternate between buy and sell
        direction = "buy" if i % 2 == 0 else "sell"
        
        # Random P&L (slightly positive bias)
        pnl = np.random.normal(100, 500)
        
        trades.append({
            "date": date + timedelta(days=i*5),
            "symbol": "SPY",
            "direction": direction,
            "quantity": 100,
            "price": 100 + np.random.randn() * 5,
            "commission": 1.0,
            "slippage": 0.5,
            "total_cost": 1.5,
        })
    
    return pd.DataFrame(trades)


class TestMetricsCalculator:
    """Tests for MetricsCalculator."""
    
    def test_initialization(self):
        """Test calculator initialization."""
        calc = MetricsCalculator()
        
        assert calc.risk_free_rate == 0.0
        assert calc.trading_days == 252
    
    def test_custom_params(self):
        """Test custom initialization parameters."""
        calc = MetricsCalculator(risk_free_rate=0.02, trading_days_per_year=250)
        
        assert calc.risk_free_rate == 0.02
        assert calc.trading_days == 250
    
    def test_calculate_all(self):
        """Test calculating all metrics."""
        calc = MetricsCalculator()
        equity_curve = generate_equity_curve()
        trades = generate_trades()
        
        metrics = calc.calculate_all(equity_curve, trades, initial_capital=100000)
        
        assert "total_return" in metrics
        assert "annualized_return" in metrics
        assert "sharpe_ratio" in metrics
        assert "sortino_ratio" in metrics
        assert "max_drawdown" in metrics
        assert "volatility" in metrics
        assert "num_trades" in metrics


class TestReturnMetrics:
    """Tests for return calculations."""
    
    def test_total_return(self):
        """Test total return calculation."""
        calc = MetricsCalculator()
        
        # 50% return
        equity_curve = pd.DataFrame({
            "total_equity": [100000, 150000]
        }, index=pd.date_range("2020-01-01", periods=2))
        equity_curve.index = equity_curve.index.tz_localize("UTC")
        
        metrics = calc.calculate_return_metrics(equity_curve, 100000)
        
        assert abs(metrics["total_return"] - 0.5) < 0.01
    
    def test_negative_return(self):
        """Test negative return calculation."""
        calc = MetricsCalculator()
        
        equity_curve = pd.DataFrame({
            "total_equity": [100000, 80000]
        }, index=pd.date_range("2020-01-01", periods=2))
        equity_curve.index = equity_curve.index.tz_localize("UTC")
        
        metrics = calc.calculate_return_metrics(equity_curve, 100000)
        
        assert metrics["total_return"] < 0
    
    def test_cagr(self):
        """Test CAGR calculation."""
        calc = MetricsCalculator()
        
        # Double in exactly 2 years = ~41% CAGR
        equity_curve = pd.DataFrame({
            "total_equity": [100000, 200000]
        }, index=pd.to_datetime(["2020-01-01", "2022-01-01"]))
        equity_curve.index = equity_curve.index.tz_localize("UTC")
        
        metrics = calc.calculate_return_metrics(equity_curve, 100000)
        
        # CAGR should be approximately 41%
        assert 0.35 < metrics["cagr"] < 0.45


class TestRiskMetrics:
    """Tests for risk metric calculations."""
    
    def test_volatility(self):
        """Test volatility calculation."""
        calc = MetricsCalculator()
        equity_curve = generate_equity_curve(volatility=0.20)
        
        metrics = calc.calculate_risk_metrics(equity_curve)
        
        # Volatility should be roughly 20% (with some variance)
        assert 0.10 < metrics["volatility"] < 0.30
    
    def test_sharpe_ratio(self):
        """Test Sharpe ratio calculation."""
        calc = MetricsCalculator()
        
        # High return, low volatility = high Sharpe
        equity_curve = generate_equity_curve(annual_return=0.20, volatility=0.10)
        
        metrics = calc.calculate_risk_metrics(equity_curve)
        
        # Should have positive Sharpe
        assert metrics["sharpe_ratio"] > 0
    
    def test_sortino_ratio(self):
        """Test Sortino ratio calculation."""
        calc = MetricsCalculator()
        equity_curve = generate_equity_curve()
        
        metrics = calc.calculate_risk_metrics(equity_curve)
        
        # Sortino should exist
        assert "sortino_ratio" in metrics


class TestDrawdownMetrics:
    """Tests for drawdown calculations."""
    
    def test_max_drawdown(self):
        """Test maximum drawdown calculation."""
        calc = MetricsCalculator()
        
        # Create equity with known drawdown
        equity = [100000, 110000, 100000, 90000, 95000, 100000]
        dates = pd.date_range("2020-01-01", periods=6)
        
        equity_curve = pd.DataFrame({"total_equity": equity}, index=dates)
        equity_curve.index = equity_curve.index.tz_localize("UTC")
        
        metrics = calc.calculate_drawdown_metrics(equity_curve)
        
        # Max drawdown should be about 18% (from 110000 to 90000)
        expected_dd = (110000 - 90000) / 110000
        assert abs(metrics["max_drawdown"] - expected_dd) < 0.01
    
    def test_no_drawdown(self):
        """Test when there's no drawdown."""
        calc = MetricsCalculator()
        
        # Monotonically increasing equity
        equity = [100000, 110000, 120000, 130000]
        dates = pd.date_range("2020-01-01", periods=4)
        
        equity_curve = pd.DataFrame({"total_equity": equity}, index=dates)
        equity_curve.index = equity_curve.index.tz_localize("UTC")
        
        metrics = calc.calculate_drawdown_metrics(equity_curve)
        
        assert metrics["max_drawdown"] == 0


class TestTradeMetrics:
    """Tests for trade statistics."""
    
    def test_num_trades(self):
        """Test trade count."""
        calc = MetricsCalculator()
        trades = generate_trades(n_trades=50)
        
        metrics = calc.calculate_trade_metrics(trades)
        
        assert metrics["num_trades"] == 50
    
    def test_win_rate(self):
        """Test win rate calculation."""
        calc = MetricsCalculator()
        
        # Note: trade metrics depend on P&L calculation which is complex
        trades = generate_trades(n_trades=20)
        metrics = calc.calculate_trade_metrics(trades)
        
        # Win rate should be between 0 and 1
        assert 0 <= metrics["win_rate"] <= 1
    
    def test_empty_trades(self):
        """Test with no trades."""
        calc = MetricsCalculator()
        trades = pd.DataFrame()
        
        metrics = calc.calculate_trade_metrics(trades)
        
        assert metrics["num_trades"] == 0
        assert metrics["win_rate"] == 0


class TestBacktestMetrics:
    """Tests for BacktestMetrics dataclass."""
    
    def test_to_dict(self):
        """Test dictionary conversion."""
        metrics = BacktestMetrics(
            strategy_name="TestStrategy",
            total_return=0.15,
            sharpe_ratio=1.5
        )
        
        d = metrics.to_dict()
        
        assert d["strategy_name"] == "TestStrategy"
        assert d["total_return"] == 0.15
        assert d["sharpe_ratio"] == 1.5
    
    def test_to_series(self):
        """Test series conversion."""
        metrics = BacktestMetrics(strategy_name="TestStrategy")
        
        s = metrics.to_series()
        
        assert isinstance(s, pd.Series)
        assert s["strategy_name"] == "TestStrategy"


class TestComparePeriods:
    """Tests for in-sample/out-of-sample comparison."""
    
    def test_no_overfit(self):
        """Test when no overfitting detected."""
        is_metrics = {"sharpe_ratio": 1.0, "annualized_return": 0.10, "max_drawdown": 0.10}
        oos_metrics = {"sharpe_ratio": 0.9, "annualized_return": 0.08, "max_drawdown": 0.12}
        
        comparison = compare_periods(is_metrics, oos_metrics)
        
        assert not comparison["overfit_detected"]
        assert len(comparison["warnings"]) == 0
    
    def test_overfit_detected(self):
        """Test when overfitting is detected."""
        # IS much better than OOS
        is_metrics = {"sharpe_ratio": 3.0, "annualized_return": 0.30, "max_drawdown": 0.05}
        oos_metrics = {"sharpe_ratio": 0.5, "annualized_return": 0.05, "max_drawdown": 0.20}
        
        comparison = compare_periods(is_metrics, oos_metrics)
        
        assert comparison["overfit_detected"]
        assert len(comparison["warnings"]) > 0
    
    def test_custom_threshold(self):
        """Test custom overfitting threshold."""
        is_metrics = {"sharpe_ratio": 2.0, "annualized_return": 0.15, "max_drawdown": 0.10}
        oos_metrics = {"sharpe_ratio": 1.0, "annualized_return": 0.08, "max_drawdown": 0.10}
        
        # With threshold=1.5, should detect overfit
        comparison = compare_periods(is_metrics, oos_metrics, threshold=1.5)
        
        assert comparison["overfit_detected"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


