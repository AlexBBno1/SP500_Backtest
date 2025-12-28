"""
Portfolio and position management for backtesting.

Tracks positions, trades, and equity over time.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime
import pandas as pd
import numpy as np

from ..cost.models import CostModel, ZeroCostModel


@dataclass
class Trade:
    """
    Represents a single trade execution.
    
    Attributes:
        date: Trade execution date
        symbol: Traded symbol
        direction: 'buy' or 'sell'
        quantity: Number of units
        price: Execution price
        commission: Commission paid
        slippage: Slippage cost
        signal_direction: Original signal (1, -1, 0)
        notes: Additional trade notes
    """
    date: pd.Timestamp
    symbol: str
    direction: str  # 'buy' or 'sell'
    quantity: float
    price: float
    commission: float = 0.0
    slippage: float = 0.0
    signal_direction: int = 0
    notes: str = ""
    
    @property
    def value(self) -> float:
        """Trade value (positive for buy, negative for sell)."""
        if self.direction == 'buy':
            return self.quantity * self.price
        else:
            return -self.quantity * self.price
    
    @property
    def total_cost(self) -> float:
        """Total transaction cost."""
        return self.commission + self.slippage
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "date": self.date.isoformat() if hasattr(self.date, 'isoformat') else str(self.date),
            "symbol": self.symbol,
            "direction": self.direction,
            "quantity": self.quantity,
            "price": self.price,
            "commission": self.commission,
            "slippage": self.slippage,
            "value": self.value,
            "total_cost": self.total_cost,
            "signal_direction": self.signal_direction,
            "notes": self.notes,
        }


@dataclass
class Position:
    """
    Represents a position in a single security.
    
    Attributes:
        symbol: Security symbol
        quantity: Number of units (positive for long, negative for short)
        entry_price: Average entry price
        entry_date: Date position was opened
        current_price: Latest price
    """
    symbol: str
    quantity: float = 0.0
    entry_price: float = 0.0
    entry_date: Optional[pd.Timestamp] = None
    current_price: float = 0.0
    
    @property
    def is_long(self) -> bool:
        return self.quantity > 0
    
    @property
    def is_short(self) -> bool:
        return self.quantity < 0
    
    @property
    def is_flat(self) -> bool:
        return self.quantity == 0
    
    @property
    def market_value(self) -> float:
        """Current market value of position."""
        return self.quantity * self.current_price
    
    @property
    def unrealized_pnl(self) -> float:
        """Unrealized profit/loss."""
        if self.is_flat:
            return 0.0
        return self.quantity * (self.current_price - self.entry_price)
    
    @property
    def unrealized_pnl_pct(self) -> float:
        """Unrealized P&L as percentage of entry value."""
        if self.is_flat or self.entry_price == 0:
            return 0.0
        return (self.current_price - self.entry_price) / self.entry_price
    
    @property
    def direction(self) -> int:
        """Position direction: 1 (long), -1 (short), 0 (flat)."""
        if self.quantity > 0:
            return 1
        elif self.quantity < 0:
            return -1
        return 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "quantity": self.quantity,
            "entry_price": self.entry_price,
            "entry_date": self.entry_date,
            "current_price": self.current_price,
            "market_value": self.market_value,
            "unrealized_pnl": self.unrealized_pnl,
            "direction": self.direction,
        }


class Portfolio:
    """
    Manages portfolio state including cash, positions, and trade history.
    
    Tracks:
    - Cash balance
    - Open positions
    - Trade history
    - Equity curve
    """
    
    def __init__(
        self,
        initial_capital: float = 100_000.0,
        cost_model: Optional[CostModel] = None,
        allow_fractional: bool = True,
        allow_short: bool = True
    ):
        """
        Initialize portfolio.
        
        Args:
            initial_capital: Starting cash balance
            cost_model: Transaction cost model
            allow_fractional: Whether to allow fractional shares
            allow_short: Whether to allow short selling
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.cost_model = cost_model or ZeroCostModel()
        self.allow_fractional = allow_fractional
        self.allow_short = allow_short
        
        # Positions
        self.positions: Dict[str, Position] = {}
        
        # Trade history
        self.trades: List[Trade] = []
        
        # Equity tracking
        self.equity_history: List[Dict[str, Any]] = []
        
        # Statistics
        self.total_commission = 0.0
        self.total_slippage = 0.0
    
    def get_position(self, symbol: str) -> Position:
        """Get position for a symbol, creating if doesn't exist."""
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol=symbol)
        return self.positions[symbol]
    
    @property
    def total_equity(self) -> float:
        """Total portfolio value (cash + positions)."""
        positions_value = sum(p.market_value for p in self.positions.values())
        return self.cash + positions_value
    
    @property
    def total_unrealized_pnl(self) -> float:
        """Total unrealized P&L across all positions."""
        return sum(p.unrealized_pnl for p in self.positions.values())
    
    @property
    def realized_pnl(self) -> float:
        """Total realized P&L (current equity - initial - unrealized)."""
        return self.total_equity - self.initial_capital - self.total_unrealized_pnl
    
    def execute_trade(
        self,
        symbol: str,
        quantity: float,
        price: float,
        date: pd.Timestamp,
        signal_direction: int = 0,
        notes: str = ""
    ) -> Optional[Trade]:
        """
        Execute a trade.
        
        Args:
            symbol: Security symbol
            quantity: Number of units (positive to buy, negative to sell)
            price: Execution price
            date: Trade date
            signal_direction: Original signal that triggered this trade
            notes: Additional notes
            
        Returns:
            Trade object if executed, None if rejected
        """
        if quantity == 0:
            return None
        
        direction = 'buy' if quantity > 0 else 'sell'
        abs_quantity = abs(quantity)
        
        # Round quantity if fractional not allowed
        if not self.allow_fractional:
            abs_quantity = int(abs_quantity)
            if abs_quantity == 0:
                return None
            quantity = abs_quantity if quantity > 0 else -abs_quantity
        
        # Check short selling
        position = self.get_position(symbol)
        resulting_quantity = position.quantity + quantity
        
        if resulting_quantity < 0 and not self.allow_short:
            # Limit to closing position only
            quantity = -position.quantity
            if quantity == 0:
                return None
            abs_quantity = abs(quantity)
            direction = 'sell'
        
        # Calculate costs
        commission = self.cost_model.get_commission(price, abs_quantity, direction)
        slippage = self.cost_model.get_slippage(price, abs_quantity, direction)
        exec_price = self.cost_model.get_execution_price(price, abs_quantity, direction)
        
        # Calculate trade value
        trade_value = abs_quantity * exec_price
        total_cost = commission + slippage
        
        # Check if we have enough cash for buy
        if direction == 'buy':
            required_cash = trade_value + total_cost
            if required_cash > self.cash:
                # Reduce quantity to fit available cash
                available_for_trade = self.cash - total_cost
                if available_for_trade <= 0:
                    return None
                abs_quantity = available_for_trade / exec_price
                if not self.allow_fractional:
                    abs_quantity = int(abs_quantity)
                if abs_quantity == 0:
                    return None
                quantity = abs_quantity
                trade_value = abs_quantity * exec_price
                commission = self.cost_model.get_commission(price, abs_quantity, direction)
                slippage = self.cost_model.get_slippage(price, abs_quantity, direction)
                total_cost = commission + slippage
        
        # Execute trade
        trade = Trade(
            date=date,
            symbol=symbol,
            direction=direction,
            quantity=abs_quantity,
            price=exec_price,
            commission=commission,
            slippage=slippage,
            signal_direction=signal_direction,
            notes=notes
        )
        
        # Update cash
        if direction == 'buy':
            self.cash -= (trade_value + total_cost)
        else:
            self.cash += (trade_value - total_cost)
        
        # Update position
        old_quantity = position.quantity
        new_quantity = old_quantity + (quantity if direction == 'buy' else -abs_quantity)
        
        if old_quantity == 0:
            # Opening new position
            position.quantity = new_quantity
            position.entry_price = exec_price
            position.entry_date = date
        elif (old_quantity > 0 and new_quantity > 0) or (old_quantity < 0 and new_quantity < 0):
            # Adding to position - update average price
            if direction == 'buy':
                total_cost_basis = (old_quantity * position.entry_price + abs_quantity * exec_price)
                position.entry_price = total_cost_basis / new_quantity
            position.quantity = new_quantity
        elif new_quantity == 0:
            # Closing position
            position.quantity = 0
            position.entry_price = 0
            position.entry_date = None
        else:
            # Flipping position
            position.quantity = new_quantity
            position.entry_price = exec_price
            position.entry_date = date
        
        # Update statistics
        self.total_commission += commission
        self.total_slippage += slippage
        
        # Record trade
        self.trades.append(trade)
        
        return trade
    
    def update_prices(
        self,
        prices: Dict[str, float],
        date: pd.Timestamp
    ):
        """
        Update current prices for all positions and record equity.
        
        Args:
            prices: Dict mapping symbol to current price
            date: Current date
        """
        for symbol, price in prices.items():
            if symbol in self.positions:
                self.positions[symbol].current_price = price
        
        # Record equity
        self.equity_history.append({
            "date": date,
            "cash": self.cash,
            "positions_value": sum(p.market_value for p in self.positions.values()),
            "total_equity": self.total_equity,
            "unrealized_pnl": self.total_unrealized_pnl,
        })
    
    def close_all_positions(
        self,
        prices: Dict[str, float],
        date: pd.Timestamp
    ) -> List[Trade]:
        """
        Close all open positions at given prices.
        
        Args:
            prices: Dict mapping symbol to closing price
            date: Closing date
            
        Returns:
            List of closing trades
        """
        closing_trades = []
        
        for symbol, position in list(self.positions.items()):
            if position.quantity != 0:
                price = prices.get(symbol, position.current_price)
                trade = self.execute_trade(
                    symbol=symbol,
                    quantity=-position.quantity,  # Opposite to close
                    price=price,
                    date=date,
                    notes="Position close"
                )
                if trade:
                    closing_trades.append(trade)
        
        return closing_trades
    
    def get_equity_curve(self) -> pd.DataFrame:
        """Get equity curve as DataFrame."""
        if not self.equity_history:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.equity_history)
        df.set_index('date', inplace=True)
        return df
    
    def get_trade_history(self) -> pd.DataFrame:
        """Get trade history as DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        
        return pd.DataFrame([t.to_dict() for t in self.trades])
    
    def get_summary(self) -> Dict[str, Any]:
        """Get portfolio summary statistics."""
        equity_curve = self.get_equity_curve()
        
        return {
            "initial_capital": self.initial_capital,
            "final_equity": self.total_equity,
            "total_return": (self.total_equity - self.initial_capital) / self.initial_capital,
            "cash": self.cash,
            "positions_value": self.total_equity - self.cash,
            "unrealized_pnl": self.total_unrealized_pnl,
            "total_trades": len(self.trades),
            "total_commission": self.total_commission,
            "total_slippage": self.total_slippage,
            "total_costs": self.total_commission + self.total_slippage,
        }
    
    def reset(self):
        """Reset portfolio to initial state."""
        self.cash = self.initial_capital
        self.positions.clear()
        self.trades.clear()
        self.equity_history.clear()
        self.total_commission = 0.0
        self.total_slippage = 0.0


