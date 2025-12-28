"""
Transaction cost models for backtesting.

Provides various cost models for simulating realistic trading costs
including commissions and slippage.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import numpy as np


class CostModel(ABC):
    """
    Abstract base class for transaction cost models.
    
    All cost models must implement the calculate_cost method.
    """
    
    @abstractmethod
    def calculate_cost(
        self,
        price: float,
        quantity: float,
        direction: str  # 'buy' or 'sell'
    ) -> float:
        """
        Calculate total transaction cost.
        
        Args:
            price: Execution price per unit
            quantity: Number of units (positive)
            direction: Trade direction ('buy' or 'sell')
            
        Returns:
            Total cost in currency units (always positive)
        """
        pass
    
    def get_execution_price(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        """
        Get the effective execution price after slippage.
        
        Args:
            price: Quoted price
            quantity: Number of units
            direction: Trade direction
            
        Returns:
            Effective execution price
        """
        # Default: no slippage adjustment
        return price
    
    def get_commission(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        """
        Get commission component only.
        
        Args:
            price: Execution price
            quantity: Number of units
            direction: Trade direction
            
        Returns:
            Commission amount
        """
        # Default implementation
        return 0.0
    
    def get_slippage(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        """
        Get slippage component only.
        
        Args:
            price: Quoted price
            quantity: Number of units
            direction: Trade direction
            
        Returns:
            Slippage amount
        """
        # Default implementation
        return 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert cost model to dictionary for serialization."""
        return {
            "type": self.__class__.__name__,
        }


class ZeroCostModel(CostModel):
    """
    Zero cost model for theoretical analysis.
    
    No commissions, no slippage. Useful for establishing
    baseline performance before costs.
    """
    
    def calculate_cost(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        return 0.0
    
    def __repr__(self) -> str:
        return "ZeroCostModel()"


@dataclass
class SimpleCostModel(CostModel):
    """
    Simple cost model with fixed commission and percentage slippage.
    
    Suitable for most ETF and stock backtesting scenarios.
    
    Attributes:
        commission_per_trade: Fixed commission per trade (USD)
        slippage_pct: Slippage as percentage of price (e.g., 0.001 = 0.1%)
        min_commission: Minimum commission per trade
    """
    commission_per_trade: float = 1.0
    slippage_pct: float = 0.0005  # 0.05%
    min_commission: float = 0.0
    
    def calculate_cost(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        """Calculate total cost (commission + slippage)."""
        commission = self.get_commission(price, quantity, direction)
        slippage = self.get_slippage(price, quantity, direction)
        return commission + slippage
    
    def get_commission(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        return max(self.commission_per_trade, self.min_commission)
    
    def get_slippage(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        trade_value = price * abs(quantity)
        return trade_value * self.slippage_pct
    
    def get_execution_price(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        """
        Get execution price after slippage.
        
        Buy: price increases by slippage
        Sell: price decreases by slippage
        """
        if direction == 'buy':
            return price * (1 + self.slippage_pct)
        else:
            return price * (1 - self.slippage_pct)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "SimpleCostModel",
            "commission_per_trade": self.commission_per_trade,
            "slippage_pct": self.slippage_pct,
            "min_commission": self.min_commission,
        }
    
    def __repr__(self) -> str:
        return (
            f"SimpleCostModel(commission={self.commission_per_trade}, "
            f"slippage={self.slippage_pct:.4%})"
        )


@dataclass
class PerShareCostModel(CostModel):
    """
    Per-share cost model commonly used by brokers.
    
    Commission is charged per share traded.
    
    Attributes:
        commission_per_share: Commission per share (USD)
        min_commission: Minimum commission per trade
        max_commission: Maximum commission per trade (optional)
        slippage_pct: Slippage as percentage
    """
    commission_per_share: float = 0.005
    min_commission: float = 1.0
    max_commission: Optional[float] = None
    slippage_pct: float = 0.0005
    
    def calculate_cost(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        commission = self.get_commission(price, quantity, direction)
        slippage = self.get_slippage(price, quantity, direction)
        return commission + slippage
    
    def get_commission(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        commission = abs(quantity) * self.commission_per_share
        commission = max(commission, self.min_commission)
        if self.max_commission is not None:
            commission = min(commission, self.max_commission)
        return commission
    
    def get_slippage(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        trade_value = price * abs(quantity)
        return trade_value * self.slippage_pct
    
    def get_execution_price(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        if direction == 'buy':
            return price * (1 + self.slippage_pct)
        else:
            return price * (1 - self.slippage_pct)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "PerShareCostModel",
            "commission_per_share": self.commission_per_share,
            "min_commission": self.min_commission,
            "max_commission": self.max_commission,
            "slippage_pct": self.slippage_pct,
        }


@dataclass
class FuturesCostModel(CostModel):
    """
    Cost model for futures trading.
    
    Commission is per contract, slippage is in ticks.
    
    Attributes:
        commission_per_contract: Commission per contract (roundtrip or one-way)
        roundtrip: If True, commission is roundtrip (charged once per trade pair)
        slippage_ticks: Slippage in number of ticks
        tick_size: Dollar value per tick
        contract_multiplier: Contract size multiplier
    """
    commission_per_contract: float = 2.25  # E-mini typical
    roundtrip: bool = False  # If True, commission covers both entry and exit
    slippage_ticks: float = 1.0
    tick_size: float = 12.50  # E-mini: $12.50 per tick (0.25 points)
    point_value: float = 50.0  # E-mini: $50 per point
    
    def calculate_cost(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        commission = self.get_commission(price, quantity, direction)
        slippage = self.get_slippage(price, quantity, direction)
        return commission + slippage
    
    def get_commission(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        commission = abs(quantity) * self.commission_per_contract
        if self.roundtrip:
            # Split roundtrip commission across entry and exit
            commission = commission / 2
        return commission
    
    def get_slippage(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        # Slippage in ticks converted to dollars
        return abs(quantity) * self.slippage_ticks * self.tick_size
    
    def get_execution_price(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        # Convert tick slippage to price
        tick_value = self.tick_size / self.point_value  # Price per tick
        slippage_price = self.slippage_ticks * tick_value
        
        if direction == 'buy':
            return price + slippage_price
        else:
            return price - slippage_price
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "FuturesCostModel",
            "commission_per_contract": self.commission_per_contract,
            "roundtrip": self.roundtrip,
            "slippage_ticks": self.slippage_ticks,
            "tick_size": self.tick_size,
            "point_value": self.point_value,
        }


@dataclass
class PercentageCostModel(CostModel):
    """
    Percentage-based cost model.
    
    Both commission and slippage are percentages of trade value.
    
    Attributes:
        commission_pct: Commission as percentage of trade value
        slippage_pct: Slippage as percentage of price
        min_commission: Minimum commission per trade
    """
    commission_pct: float = 0.001  # 0.1%
    slippage_pct: float = 0.0005  # 0.05%
    min_commission: float = 0.0
    
    def calculate_cost(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        commission = self.get_commission(price, quantity, direction)
        slippage = self.get_slippage(price, quantity, direction)
        return commission + slippage
    
    def get_commission(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        trade_value = price * abs(quantity)
        commission = trade_value * self.commission_pct
        return max(commission, self.min_commission)
    
    def get_slippage(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        trade_value = price * abs(quantity)
        return trade_value * self.slippage_pct
    
    def get_execution_price(
        self,
        price: float,
        quantity: float,
        direction: str
    ) -> float:
        if direction == 'buy':
            return price * (1 + self.slippage_pct)
        else:
            return price * (1 - self.slippage_pct)


def create_cost_model(
    model_type: str = "simple",
    **kwargs
) -> CostModel:
    """
    Factory function to create cost models.
    
    Args:
        model_type: Type of cost model ('zero', 'simple', 'per_share', 
                   'futures', 'percentage')
        **kwargs: Model-specific parameters
        
    Returns:
        CostModel instance
    """
    models = {
        "zero": ZeroCostModel,
        "simple": SimpleCostModel,
        "per_share": PerShareCostModel,
        "futures": FuturesCostModel,
        "percentage": PercentageCostModel,
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown cost model: {model_type}. Available: {list(models.keys())}")
    
    model_class = models[model_type]
    
    if model_type == "zero":
        return model_class()
    else:
        return model_class(**kwargs)


# Default cost models for different asset types
DEFAULT_ETF_COST_MODEL = SimpleCostModel(
    commission_per_trade=1.0,
    slippage_pct=0.0005,
)

DEFAULT_FUTURES_COST_MODEL = FuturesCostModel(
    commission_per_contract=2.25,
    slippage_ticks=1.0,
)


