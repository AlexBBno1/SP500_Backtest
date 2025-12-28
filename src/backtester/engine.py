"""
Backtest engine for executing trading strategies.

The core simulation engine that runs strategies against historical data.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import pandas as pd
import numpy as np
from datetime import datetime

from ..strategies.base import BaseStrategy
from ..cost.models import CostModel, SimpleCostModel
from ..config import BacktestConfig, DEFAULT_CONFIG
from .portfolio import Portfolio, Trade


@dataclass
class BacktestResult:
    """
    Contains all results from a backtest run.
    
    Attributes:
        strategy: Strategy that was backtested
        config: Backtest configuration used
        equity_curve: DataFrame with equity over time
        trades: DataFrame with all trades
        signals: Series with all signals
        metrics: Dict with performance metrics
        metadata: Additional information
    """
    strategy: BaseStrategy
    config: BacktestConfig
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    signals: pd.Series
    metrics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __repr__(self) -> str:
        return (
            f"BacktestResult(strategy={self.strategy.name}, "
            f"trades={len(self.trades)}, "
            f"return={self.metrics.get('total_return', 0):.2%})"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for serialization."""
        return {
            "strategy_name": self.strategy.name,
            "strategy_params": self.strategy.params,
            "config": {
                "initial_capital": self.config.initial_capital,
                "position_size": self.config.position_size,
                "allow_short": self.config.allow_short,
            },
            "metrics": self.metrics,
            "metadata": self.metadata,
            "num_trades": len(self.trades),
        }


class BacktestEngine:
    """
    Core backtesting engine.
    
    Executes trading strategies against historical price data,
    managing positions and calculating performance.
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        strategy: BaseStrategy,
        cost_model: Optional[CostModel] = None,
        config: Optional[BacktestConfig] = None
    ):
        """
        Initialize the backtest engine.
        
        Args:
            data: Historical OHLCV data with DatetimeIndex
            strategy: Trading strategy to backtest
            cost_model: Transaction cost model
            config: Backtest configuration
        """
        self.data = data.copy()
        self.strategy = strategy
        self.cost_model = cost_model or SimpleCostModel()
        self.config = config or BacktestConfig()
        
        # Validate data
        self._validate_data()
        
        # Initialize portfolio
        self.portfolio = Portfolio(
            initial_capital=self.config.initial_capital,
            cost_model=self.cost_model,
            allow_fractional=self.config.allow_fractional,
            allow_short=self.config.allow_short
        )
        
        # State tracking
        self._signals: Optional[pd.Series] = None
        self._run_complete = False
    
    def _validate_data(self):
        """Validate input data."""
        if not isinstance(self.data.index, pd.DatetimeIndex):
            raise ValueError("Data must have DatetimeIndex")
        
        required_cols = ['close']
        missing = [c for c in required_cols if c not in self.data.columns]
        if missing:
            raise ValueError(f"Data missing required columns: {missing}")
        
        if len(self.data) < 2:
            raise ValueError("Data must have at least 2 rows")
    
    def run(self) -> BacktestResult:
        """
        Run the backtest.
        
        Returns:
            BacktestResult with all performance data
        """
        # Reset portfolio
        self.portfolio.reset()
        
        # Get symbol from data (assume single symbol for now)
        symbol = self.data.attrs.get('symbol', 'UNKNOWN')
        
        # Generate signals
        #
        # NOTE:
        # - Signals can be either direction-only (-1/0/1) OR position-scaled exposure
        #   (e.g. 0.0 for flat, 0.7 for 70% long, -0.5 for 50% short).
        # - Execution timing is controlled by BacktestConfig.execution_price and signal_lag:
        #   - 'close': execute on same bar close
        #   - 'open': execute on same bar open
        #   - 'next_open': execute on NEXT bar open (signals are shifted by 1)
        signals = self.strategy.generate_signals(self.data).astype(float)
        self._signals = signals

        # Determine execution price series + how much to lag signals
        exec_mode = (self.config.execution_price or "close").lower()
        signal_shift = int(self.config.signal_lag or 0)

        if exec_mode == "next_open":
            # Trade at next bar open based on prior bar signal
            exec_price_col = "open" if "open" in self.data.columns else "close"
            signal_shift += 1
        elif exec_mode == "open":
            exec_price_col = "open" if "open" in self.data.columns else "close"
        else:
            # Default: 'close'
            exec_price_col = "close"

        prices = self.data[exec_price_col] if exec_price_col in self.data.columns else self.data["close"]

        # Shift signals to match execution timing (prevents lookahead for next_open)
        exec_signals = signals.shift(signal_shift).fillna(0.0)
        
        # Simulate trading
        prev_signal = 0.0
        
        for i in range(len(self.data)):
            date = self.data.index[i]
            current_signal = float(exec_signals.iloc[i])
            current_price = prices.iloc[i]
            
            # Update portfolio prices
            self.portfolio.update_prices({symbol: current_price}, date)
            
            # Check for signal change
            if current_signal != prev_signal:
                self._execute_signal_change(
                    symbol=symbol,
                    old_signal=prev_signal,
                    new_signal=current_signal,
                    price=current_price,
                    date=date
                )
            
            prev_signal = current_signal
        
        # Close any remaining positions at the end
        if not self.portfolio.get_position(symbol).is_flat:
            final_price = prices.iloc[-1]
            final_date = self.data.index[-1]
            self.portfolio.close_all_positions({symbol: final_price}, final_date)
            self.portfolio.update_prices({symbol: final_price}, final_date)
        
        self._run_complete = True
        
        # Build result
        return self._build_result(symbol)
    
    def _execute_signal_change(
        self,
        symbol: str,
        old_signal: float,
        new_signal: float,
        price: float,
        date: pd.Timestamp
    ):
        """
        Execute trades based on signal change.
        
        Signal transitions:
        - 0 → 1: Buy to open long
        - 0 → -1: Sell to open short
        - 1 → 0: Sell to close long
        - -1 → 0: Buy to close short
        - 1 → -1: Sell to close long, then sell to open short
        - -1 → 1: Buy to close short, then buy to open long
        """
        position = self.portfolio.get_position(symbol)
        current_qty = position.quantity

        # Interpret signal as target exposure multiplier (can be fractional, can exceed 1.0)
        # Direction comes from sign; magnitude is desired exposure.
        signal_dir = float(np.sign(new_signal))
        signal_mag = float(abs(new_signal))

        # Calculate target quantity based on desired exposure and base position_size
        base_size = float(self.config.position_size)
        target_value = self.portfolio.total_equity * base_size * signal_mag
        target_qty = (target_value / price) * signal_dir if price > 0 else 0.0
        
        # Calculate quantity change needed
        qty_change = target_qty - current_qty
        
        if abs(qty_change) > 0.01:  # Avoid tiny trades
            self.portfolio.execute_trade(
                symbol=symbol,
                quantity=qty_change,
                price=price,
                date=date,
                signal_direction=int(np.sign(new_signal)),
                notes=f"Signal(exposure): {old_signal:.3f} → {new_signal:.3f}"
            )
    
    def _build_result(self, symbol: str) -> BacktestResult:
        """Build BacktestResult from completed backtest."""
        from ..evaluation.metrics import MetricsCalculator
        
        equity_curve = self.portfolio.get_equity_curve()
        trades_df = self.portfolio.get_trade_history()
        
        # Calculate metrics
        calculator = MetricsCalculator()
        metrics = calculator.calculate_all(
            equity_curve=equity_curve,
            trades=trades_df,
            initial_capital=self.config.initial_capital
        )
        
        # Add cost information
        summary = self.portfolio.get_summary()
        metrics["total_commission"] = summary["total_commission"]
        metrics["total_slippage"] = summary["total_slippage"]
        metrics["total_costs"] = summary["total_costs"]
        metrics["cost_drag"] = summary["total_costs"] / self.config.initial_capital
        
        # Build metadata
        metadata = {
            "symbol": symbol,
            "start_date": self.data.index[0].isoformat(),
            "end_date": self.data.index[-1].isoformat(),
            "data_rows": len(self.data),
            "cost_model": self.cost_model.to_dict() if hasattr(self.cost_model, 'to_dict') else str(self.cost_model),
            "run_timestamp": datetime.now().isoformat(),
        }
        
        return BacktestResult(
            strategy=self.strategy,
            config=self.config,
            equity_curve=equity_curve,
            trades=trades_df,
            signals=self._signals,
            metrics=metrics,
            metadata=metadata
        )
    
    def get_signals(self) -> pd.Series:
        """Get generated signals."""
        return self._signals
    
    def get_indicators(self) -> Optional[pd.DataFrame]:
        """Get strategy indicators if available."""
        return self.strategy.get_indicators()


def run_backtest(
    data: pd.DataFrame,
    strategy: BaseStrategy,
    initial_capital: float = 100_000.0,
    commission: float = 1.0,
    slippage_pct: float = 0.0005,
    allow_short: bool = True
) -> BacktestResult:
    """
    Convenience function to run a backtest with common settings.
    
    Args:
        data: Historical OHLCV data
        strategy: Trading strategy
        initial_capital: Starting capital
        commission: Commission per trade
        slippage_pct: Slippage as percentage
        allow_short: Whether to allow short selling
        
    Returns:
        BacktestResult
    """
    config = BacktestConfig(
        initial_capital=initial_capital,
        allow_short=allow_short
    )
    
    cost_model = SimpleCostModel(
        commission_per_trade=commission,
        slippage_pct=slippage_pct
    )
    
    engine = BacktestEngine(
        data=data,
        strategy=strategy,
        cost_model=cost_model,
        config=config
    )
    
    return engine.run()


class WalkForwardEngine:
    """
    Walk-forward optimization engine.
    
    Divides data into multiple in-sample/out-of-sample periods
    and performs rolling optimization.
    
    Future enhancement - not fully implemented in MVP.
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        strategy_class: type,
        param_grid: Dict[str, List],
        in_sample_size: int = 252 * 5,  # 5 years
        out_of_sample_size: int = 252,  # 1 year
        step_size: int = 252  # 1 year
    ):
        """
        Initialize walk-forward engine.
        
        Args:
            data: Full historical data
            strategy_class: Strategy class to optimize
            param_grid: Parameter grid for optimization
            in_sample_size: Number of days for in-sample period
            out_of_sample_size: Number of days for out-of-sample period
            step_size: Number of days to step forward
        """
        self.data = data
        self.strategy_class = strategy_class
        self.param_grid = param_grid
        self.in_sample_size = in_sample_size
        self.out_of_sample_size = out_of_sample_size
        self.step_size = step_size
    
    def run(self) -> List[Dict[str, Any]]:
        """
        Run walk-forward optimization.
        
        Returns:
            List of results for each walk-forward period
        """
        raise NotImplementedError(
            "Walk-forward optimization not implemented in MVP. "
            "Use GridSearch with fixed IS/OOS split instead."
        )


