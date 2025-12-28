"""
Performance metrics calculation for backtesting.

Calculates all standard performance metrics including returns,
risk measures, and trade statistics.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
import pandas as pd
import numpy as np


@dataclass
class BacktestMetrics:
    """
    Standardized backtest metrics output.
    
    All strategies output these same fields for comparison.
    """
    # Identification
    strategy_name: str = ""
    parameter_set: Dict[str, Any] = field(default_factory=dict)
    symbol: str = ""
    period_start: str = ""
    period_end: str = ""
    data_source: str = ""
    period_type: str = ""  # 'in_sample' or 'out_of_sample'
    
    # Return metrics
    total_return: float = 0.0  # Total return (%)
    annualized_return: float = 0.0  # Annualized return (%)
    cagr: float = 0.0  # Compound annual growth rate
    
    # Risk metrics
    volatility: float = 0.0  # Annualized volatility (%)
    sharpe_ratio: float = 0.0  # Sharpe ratio (rf=0)
    sortino_ratio: float = 0.0  # Sortino ratio
    calmar_ratio: float = 0.0  # CAGR / Max Drawdown
    
    # Drawdown metrics
    max_drawdown: float = 0.0  # Maximum drawdown (%)
    max_drawdown_duration: int = 0  # Days in max drawdown
    avg_drawdown: float = 0.0  # Average drawdown (%)
    
    # Trade statistics
    num_trades: int = 0  # Total number of trades
    win_rate: float = 0.0  # Winning trade percentage
    avg_win: float = 0.0  # Average winning trade (%)
    avg_loss: float = 0.0  # Average losing trade (%)
    profit_factor: float = 0.0  # Gross profit / Gross loss
    avg_holding_period: float = 0.0  # Average days per trade
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    
    # Cost metrics
    total_commission: float = 0.0
    total_slippage: float = 0.0
    cost_drag: float = 0.0  # Total costs as % of initial capital
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "strategy_name": self.strategy_name,
            "parameter_set": str(self.parameter_set),
            "symbol": self.symbol,
            "period_start": self.period_start,
            "period_end": self.period_end,
            "data_source": self.data_source,
            "period_type": self.period_type,
            "total_return": self.total_return,
            "annualized_return": self.annualized_return,
            "cagr": self.cagr,
            "volatility": self.volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "max_drawdown": self.max_drawdown,
            "max_drawdown_duration": self.max_drawdown_duration,
            "avg_drawdown": self.avg_drawdown,
            "num_trades": self.num_trades,
            "win_rate": self.win_rate,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "profit_factor": self.profit_factor,
            "avg_holding_period": self.avg_holding_period,
            "max_consecutive_wins": self.max_consecutive_wins,
            "max_consecutive_losses": self.max_consecutive_losses,
            "total_commission": self.total_commission,
            "total_slippage": self.total_slippage,
            "cost_drag": self.cost_drag,
        }
    
    def to_series(self) -> pd.Series:
        """Convert to pandas Series."""
        return pd.Series(self.to_dict())


class MetricsCalculator:
    """
    Calculates performance metrics from equity curve and trades.
    """
    
    def __init__(
        self,
        risk_free_rate: float = 0.0,
        trading_days_per_year: int = 252
    ):
        """
        Initialize calculator.
        
        Args:
            risk_free_rate: Annual risk-free rate for Sharpe calculation
            trading_days_per_year: Number of trading days per year
        """
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days_per_year
    
    def calculate_all(
        self,
        equity_curve: pd.DataFrame,
        trades: pd.DataFrame,
        initial_capital: float
    ) -> Dict[str, Any]:
        """
        Calculate all performance metrics.
        
        Args:
            equity_curve: DataFrame with 'total_equity' column
            trades: DataFrame with trade history
            initial_capital: Starting capital
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {}
        
        # Return metrics
        return_metrics = self.calculate_return_metrics(equity_curve, initial_capital)
        metrics.update(return_metrics)
        
        # Risk metrics
        risk_metrics = self.calculate_risk_metrics(equity_curve)
        metrics.update(risk_metrics)
        
        # Drawdown metrics
        dd_metrics = self.calculate_drawdown_metrics(equity_curve)
        metrics.update(dd_metrics)
        
        # Trade statistics
        if len(trades) > 0:
            trade_metrics = self.calculate_trade_metrics(trades)
            metrics.update(trade_metrics)
        else:
            # Default trade metrics
            metrics.update({
                "num_trades": 0,
                "win_rate": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "avg_holding_period": 0.0,
                "max_consecutive_wins": 0,
                "max_consecutive_losses": 0,
            })
        
        # Exposure (time in market)
        # For single-asset backtests, approximate exposure as mean(abs(positions_value) / total_equity).
        # This uses portfolio state recorded by Portfolio.update_prices().
        exposure = 0.0
        if isinstance(equity_curve, pd.DataFrame) and len(equity_curve) > 1:
            if "positions_value" in equity_curve.columns and "total_equity" in equity_curve.columns:
                denom = equity_curve["total_equity"].replace(0, np.nan).astype(float)
                numer = equity_curve["positions_value"].astype(float).abs()
                expo_series = (numer / denom).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                exposure = float(expo_series.mean())

        metrics["exposure"] = exposure

        # Unified output aliases (per research requirement)
        # Keep existing keys for backward compatibility.
        metrics["AnnReturn"] = float(metrics.get("annualized_return", 0.0))
        metrics["Sharpe"] = float(metrics.get("sharpe_ratio", 0.0))
        metrics["Sortino"] = float(metrics.get("sortino_ratio", 0.0))
        metrics["MaxDrawdown"] = float(metrics.get("max_drawdown", 0.0))
        metrics["Trades"] = int(metrics.get("num_trades", 0))
        metrics["WinRate"] = float(metrics.get("win_rate", 0.0))
        metrics["AvgHold"] = float(metrics.get("avg_holding_period", 0.0))
        metrics["Exposure"] = float(exposure)

        return metrics
    
    def calculate_return_metrics(
        self,
        equity_curve: pd.DataFrame,
        initial_capital: float
    ) -> Dict[str, float]:
        """Calculate return-based metrics."""
        if len(equity_curve) == 0:
            return {
                "total_return": 0.0,
                "annualized_return": 0.0,
                "cagr": 0.0,
            }
        
        equity = equity_curve['total_equity']
        final_equity = equity.iloc[-1]
        
        # Total return
        total_return = (final_equity - initial_capital) / initial_capital
        
        # Time in years
        days = (equity.index[-1] - equity.index[0]).days
        years = max(days / 365.25, 1/365.25)  # Avoid division by zero
        
        # CAGR
        if final_equity > 0 and initial_capital > 0:
            cagr = (final_equity / initial_capital) ** (1 / years) - 1
        else:
            cagr = 0.0
        
        # Annualized return (simple)
        annualized_return = total_return / years if years > 0 else 0.0
        
        return {
            "total_return": total_return,
            "annualized_return": annualized_return,
            "cagr": cagr,
        }
    
    def calculate_risk_metrics(
        self,
        equity_curve: pd.DataFrame
    ) -> Dict[str, float]:
        """Calculate risk-adjusted metrics."""
        if len(equity_curve) < 2:
            return {
                "volatility": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
            }
        
        equity = equity_curve['total_equity']
        
        # Daily returns
        returns = equity.pct_change().dropna()
        
        if len(returns) == 0:
            return {
                "volatility": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
            }
        
        # Annualized volatility
        volatility = returns.std() * np.sqrt(self.trading_days)
        
        # Sharpe ratio
        mean_return = returns.mean() * self.trading_days
        daily_rf = self.risk_free_rate / self.trading_days
        excess_returns = returns - daily_rf
        
        if volatility > 0:
            sharpe_ratio = (mean_return - self.risk_free_rate) / volatility
        else:
            sharpe_ratio = 0.0
        
        # Sortino ratio (using downside deviation)
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0:
            downside_std = np.sqrt((downside_returns ** 2).mean()) * np.sqrt(self.trading_days)
            sortino_ratio = (mean_return - self.risk_free_rate) / downside_std if downside_std > 0 else 0.0
        else:
            sortino_ratio = sharpe_ratio  # No downside, use Sharpe
        
        return {
            "volatility": volatility,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
        }
    
    def calculate_drawdown_metrics(
        self,
        equity_curve: pd.DataFrame
    ) -> Dict[str, float]:
        """Calculate drawdown metrics."""
        if len(equity_curve) == 0:
            return {
                "max_drawdown": 0.0,
                "max_drawdown_duration": 0,
                "avg_drawdown": 0.0,
                "calmar_ratio": 0.0,
            }
        
        equity = equity_curve['total_equity']
        
        # Calculate running maximum
        running_max = equity.cummax()
        
        # Drawdown series
        drawdown = (equity - running_max) / running_max
        
        # Maximum drawdown
        max_drawdown = abs(drawdown.min())
        
        # Drawdown duration
        is_drawdown = drawdown < 0
        if is_drawdown.any():
            # Find drawdown periods
            dd_groups = (~is_drawdown).cumsum()
            dd_lengths = is_drawdown.groupby(dd_groups).sum()
            max_dd_duration = int(dd_lengths.max()) if len(dd_lengths) > 0 else 0
        else:
            max_dd_duration = 0
        
        # Average drawdown
        avg_drawdown = abs(drawdown[drawdown < 0].mean()) if (drawdown < 0).any() else 0.0
        
        # Calmar ratio
        cagr = self.calculate_return_metrics(
            equity_curve, 
            equity.iloc[0]
        ).get("cagr", 0.0)
        
        calmar_ratio = cagr / max_drawdown if max_drawdown > 0 else 0.0
        
        return {
            "max_drawdown": max_drawdown,
            "max_drawdown_duration": max_dd_duration,
            "avg_drawdown": avg_drawdown,
            "calmar_ratio": calmar_ratio,
        }
    
    def calculate_trade_metrics(
        self,
        trades: pd.DataFrame
    ) -> Dict[str, float]:
        """Calculate trade-based metrics."""
        if len(trades) == 0:
            return {
                "num_trades": 0,
                "win_rate": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "avg_holding_period": 0.0,
                "max_consecutive_wins": 0,
                "max_consecutive_losses": 0,
            }
        
        num_trades = len(trades)
        
        # Calculate P&L for each trade
        # We need to pair entries and exits
        trade_pnls = self._calculate_trade_pnls(trades)
        
        if len(trade_pnls) == 0:
            return {
                "num_trades": num_trades,
                "win_rate": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "avg_holding_period": 0.0,
                "max_consecutive_wins": 0,
                "max_consecutive_losses": 0,
            }
        
        wins = trade_pnls[trade_pnls > 0]
        losses = trade_pnls[trade_pnls < 0]
        
        win_rate = len(wins) / len(trade_pnls) if len(trade_pnls) > 0 else 0.0
        avg_win = wins.mean() if len(wins) > 0 else 0.0
        avg_loss = losses.mean() if len(losses) > 0 else 0.0
        
        gross_profit = wins.sum() if len(wins) > 0 else 0.0
        gross_loss = abs(losses.sum()) if len(losses) > 0 else 0.0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Consecutive wins/losses
        is_win = (trade_pnls > 0).astype(int)
        max_consecutive_wins, max_consecutive_losses = self._max_consecutive(is_win)
        
        # Average holding period (approximate from trade count)
        if 'date' in trades.columns and len(trades) >= 2:
            dates = pd.to_datetime(trades['date'])
            total_days = (dates.max() - dates.min()).days
            avg_holding = total_days / (len(trade_pnls)) if len(trade_pnls) > 0 else 0
        else:
            avg_holding = 0.0
        
        return {
            "num_trades": num_trades,
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor if profit_factor != float('inf') else 999.99,
            "avg_holding_period": avg_holding,
            "max_consecutive_wins": max_consecutive_wins,
            "max_consecutive_losses": max_consecutive_losses,
        }
    
    def _calculate_trade_pnls(self, trades: pd.DataFrame) -> pd.Series:
        """Calculate P&L for each round-trip trade."""
        if len(trades) == 0:
            return pd.Series()
        
        # Simple approach: calculate cumulative P&L changes
        pnls = []
        position_value = 0.0
        position_qty = 0.0
        
        for _, trade in trades.iterrows():
            qty = trade['quantity']
            price = trade['price']
            direction = trade['direction']
            cost = trade.get('total_cost', 0)
            
            if direction == 'buy':
                # Buying: either opening or closing short
                if position_qty < 0:  # Closing short
                    pnl = position_qty * (price - position_value / abs(position_qty)) - cost
                    pnls.append(pnl)
                    position_qty += qty
                    if position_qty > 0:
                        position_value = position_qty * price
                    else:
                        position_value = position_qty * price
                else:  # Opening or adding to long
                    position_value += qty * price
                    position_qty += qty
            else:  # sell
                # Selling: either closing long or opening short
                if position_qty > 0:  # Closing long
                    avg_entry = position_value / position_qty
                    pnl = qty * (price - avg_entry) - cost
                    pnls.append(pnl)
                    position_qty -= qty
                    if position_qty > 0:
                        position_value = position_qty * avg_entry
                    else:
                        position_value = position_qty * price
                else:  # Opening or adding to short
                    position_value += qty * price
                    position_qty -= qty
        
        return pd.Series(pnls)
    
    def _max_consecutive(self, is_win: pd.Series) -> tuple:
        """Calculate maximum consecutive wins and losses."""
        if len(is_win) == 0:
            return 0, 0
        
        max_wins = 0
        max_losses = 0
        current_wins = 0
        current_losses = 0
        
        for w in is_win:
            if w == 1:
                current_wins += 1
                current_losses = 0
                max_wins = max(max_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_losses = max(max_losses, current_losses)
        
        return max_wins, max_losses


def compare_periods(
    in_sample_metrics: Dict[str, Any],
    out_of_sample_metrics: Dict[str, Any],
    threshold: float = 2.0
) -> Dict[str, Any]:
    """
    Compare in-sample and out-of-sample metrics for overfitting detection.
    
    Args:
        in_sample_metrics: Metrics from training period
        out_of_sample_metrics: Metrics from test period
        threshold: Ratio threshold for overfitting warning
        
    Returns:
        Comparison results with warnings
    """
    comparison = {
        "warnings": [],
        "in_sample": in_sample_metrics,
        "out_of_sample": out_of_sample_metrics,
    }
    
    # Check Sharpe ratio degradation
    is_sharpe = in_sample_metrics.get("sharpe_ratio", 0)
    oos_sharpe = out_of_sample_metrics.get("sharpe_ratio", 0)
    
    if oos_sharpe > 0 and is_sharpe / oos_sharpe > threshold:
        comparison["warnings"].append(
            f"Sharpe ratio degraded significantly: IS={is_sharpe:.2f} vs OOS={oos_sharpe:.2f}"
        )
    
    # Check return degradation
    is_return = in_sample_metrics.get("annualized_return", 0)
    oos_return = out_of_sample_metrics.get("annualized_return", 0)
    
    if oos_return > 0 and is_return / oos_return > threshold:
        comparison["warnings"].append(
            f"Returns degraded significantly: IS={is_return:.1%} vs OOS={oos_return:.1%}"
        )
    
    # Check max drawdown increase
    is_dd = in_sample_metrics.get("max_drawdown", 0)
    oos_dd = out_of_sample_metrics.get("max_drawdown", 0)
    
    if is_dd > 0 and oos_dd / is_dd > threshold:
        comparison["warnings"].append(
            f"Max drawdown increased significantly: IS={is_dd:.1%} vs OOS={oos_dd:.1%}"
        )
    
    comparison["overfit_detected"] = len(comparison["warnings"]) > 0
    
    return comparison


