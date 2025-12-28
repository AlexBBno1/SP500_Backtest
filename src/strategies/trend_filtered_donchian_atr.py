"""
Trend Filtered Donchian ATR Strategy.

A trend-following breakout strategy combining:
- EMA trend filter (only long when price > EMA)
- Donchian Channel breakout entry
- Multiple exit conditions (Donchian low, ATR stop, Chandelier trailing stop)
- Cooldown period after exits
- Volatility-targeted position sizing

This is a LONG-ONLY strategy designed for daily timeframe data.
"""

from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np

from .base import BaseStrategy, validate_data


class ExitReason(Enum):
    """Exit reason tracking for analysis."""
    NONE = "none"
    DONCHIAN_LOW = "donchian_low"
    ATR_STOP = "atr_stop"
    CHANDELIER = "chandelier"
    END_OF_DATA = "end_of_data"


@dataclass
class TradeState:
    """Track current trade state for multi-exit logic."""
    in_position: bool = False
    entry_date: Optional[pd.Timestamp] = None
    entry_price: float = 0.0
    initial_stop: float = 0.0
    highest_since_entry: float = 0.0
    atr_at_entry: float = 0.0
    cooldown_until: Optional[pd.Timestamp] = None
    position_size: float = 1.0
    exit_reason: ExitReason = ExitReason.NONE


class TrendFilteredDonchianATRStrategy(BaseStrategy):
    """
    Trend Filtered Donchian ATR Breakout Strategy (Long-Only).
    
    Strategy Logic:
    ===============
    
    A) Trend Filter:
       - Calculate EMA(ema_length)
       - Only allow long entries when Close > EMA
       
    B) Entry Conditions:
       - Calculate DonchianHigh(N) = rolling_max(High, N)
       - Entry signal: Close > previous bar's DonchianHigh(N)
       - Execute on NEXT bar's open (avoid lookahead)
       
    C) Exit Conditions (any triggers exit on next bar):
       1) Donchian Low Break:
          - DonchianLow(M) = rolling_min(Low, M)
          - Exit if Close < previous bar's DonchianLow(M)
          
       2) ATR Initial Stop:
          - Initial stop = EntryPrice - k_stop * ATR(L)
          - Exit if Low <= stop_price
          
       3) Chandelier Trailing Stop:
          - trail_stop = highest_since_entry - k_trail * ATR(L)
          - Exit if Low <= trail_stop
          
    D) Cooldown Period:
       - After exit, wait cooldown_days before new entry
       
    E) Position Sizing (Volatility Targeting):
       - target_vol: Target daily volatility (e.g., 1%)
       - est_vol: ATR(L) / Close
       - position_size = clamp(target_vol / est_vol, min_leverage, max_leverage)
    
    Parameters:
    -----------
    - donchian_entry_window (N): Entry channel lookback (default: 50)
    - donchian_exit_window (M): Exit channel lookback (default: 20)
    - ema_length: Trend filter EMA period (default: 200)
    - atr_length (L): ATR period for stops (default: 14)
    - k_stop: Initial stop multiplier (default: 2.0)
    - k_trail: Trailing stop multiplier (default: 3.0)
    - cooldown_days: Days to wait after exit (default: 5)
    - target_vol: Target daily volatility, None to disable (default: 0.01)
    - min_leverage: Minimum position size multiplier (default: 0.5)
    - max_leverage: Maximum position size multiplier (default: 2.0)
    - use_next_open: Execute on next bar open vs close (default: True)
    
    Lookahead Prevention:
    ---------------------
    - All indicator comparisons use PREVIOUS bar's values
    - All trade executions happen on NEXT bar
    - Signals on bar T, execution on bar T+1
    
    Note:
    -----
    This strategy returns position direction signals (0 or 1 for long-only).
    The BacktestEngine handles actual position sizing and execution.
    """
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize the strategy with parameters.
        
        Merges provided params with defaults to ensure all required params exist.
        """
        # Merge provided params with defaults
        default_params = self.get_default_params()
        if params:
            default_params.update(params)
        super().__init__(default_params)
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            # Donchian Channel parameters
            "donchian_entry_window": 50,   # N: Entry channel
            "donchian_exit_window": 20,    # M: Exit channel
            
            # Trend filter
            "ema_length": 200,
            
            # ATR and stop parameters
            "atr_length": 14,              # L: ATR period
            "k_stop": 2.0,                 # Initial stop multiplier
            "k_trail": 3.0,                # Trailing stop multiplier
            
            # Trade management
            "cooldown_days": 5,
            
            # Position sizing (volatility targeting)
            "target_vol": 0.01,            # 1% daily vol target, None to disable
            "min_leverage": 0.5,
            "max_leverage": 2.0,
            
            # Execution
            "use_next_open": True,         # Execute on next open vs close
            
            # Price columns
            "price_column": "close",
        }
    
    def validate_params(self):
        """Validate strategy parameters."""
        p = self.params
        
        if p.get("donchian_entry_window", 50) <= 0:
            raise ValueError("donchian_entry_window must be positive")
        if p.get("donchian_exit_window", 20) <= 0:
            raise ValueError("donchian_exit_window must be positive")
        if p.get("ema_length", 200) <= 0:
            raise ValueError("ema_length must be positive")
        if p.get("atr_length", 14) <= 0:
            raise ValueError("atr_length must be positive")
        if p.get("k_stop", 2.0) <= 0:
            raise ValueError("k_stop must be positive")
        if p.get("k_trail", 3.0) <= 0:
            raise ValueError("k_trail must be positive")
        if p.get("cooldown_days", 5) < 0:
            raise ValueError("cooldown_days cannot be negative")
        
        target_vol = p.get("target_vol")
        if target_vol is not None and target_vol <= 0:
            raise ValueError("target_vol must be positive or None")
    
    def get_param_grid(self) -> Dict[str, List[Any]]:
        """Return parameter grid for optimization."""
        return {
            "donchian_entry_window": [20, 50, 100],
            "donchian_exit_window": [10, 20, 50],
            "ema_length": [150, 200, 250],
            "atr_length": [14, 20],
            "k_stop": [2.0, 3.0],
            "k_trail": [2.0, 3.0, 4.0],
            "cooldown_days": [0, 5, 10],
            # target_vol can be searched but keep grid manageable
            # "target_vol": [0.005, 0.01, 0.015],
        }
    
    def get_required_columns(self) -> List[str]:
        return ["open", "high", "low", "close"]
    
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals based on Trend Filtered Donchian ATR strategy.
        
        IMPORTANT: This strategy uses PREVIOUS bar's indicators for decisions
        and signals for NEXT bar execution to prevent lookahead bias.
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            Series of signals: 1 (long), 0 (flat)
            Note: This is long-only strategy, no -1 signals
        """
        validate_data(data, self.get_required_columns())
        
        # Extract parameters
        N = self.params["donchian_entry_window"]
        M = self.params["donchian_exit_window"]
        ema_len = self.params["ema_length"]
        atr_len = self.params["atr_length"]
        k_stop = self.params["k_stop"]
        k_trail = self.params["k_trail"]
        cooldown_days = self.params["cooldown_days"]
        target_vol = self.params.get("target_vol")
        min_lev = self.params.get("min_leverage", 0.5)
        max_lev = self.params.get("max_leverage", 2.0)
        
        # Calculate indicators
        close = data["close"]
        high = data["high"]
        low = data["low"]
        
        # EMA for trend filter
        ema = close.ewm(span=ema_len, adjust=False).mean()
        
        # Donchian Channels
        donchian_high = high.rolling(window=N).max()
        donchian_low = low.rolling(window=M).min()
        
        # ATR (Wilder's method)
        atr = self._calculate_atr(data, atr_len)
        
        # Shift indicators by 1 to use PREVIOUS bar's values (prevent lookahead)
        prev_donchian_high = donchian_high.shift(1)
        prev_donchian_low = donchian_low.shift(1)
        prev_ema = ema.shift(1)
        prev_atr = atr.shift(1)
        
        # Store indicators for analysis
        self._indicators = pd.DataFrame({
            "close": close,
            "high": high,
            "low": low,
            "ema": ema,
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "atr": atr,
            "prev_donchian_high": prev_donchian_high,
            "prev_donchian_low": prev_donchian_low,
        }, index=data.index)
        
        # Initialize signals and state
        #
        # NOTE:
        # Signals are returned as target exposure (float):
        # - 0.0 = flat
        # - >0 = long exposure multiplier (e.g. 0.7 = 70% long, 1.0 = fully invested)
        # This enables volatility targeting via target_vol / position_size.
        signals = pd.Series(0.0, index=data.index, dtype=float)
        state = TradeState()
        
        # Track position sizing for reporting
        position_sizes = pd.Series(1.0, index=data.index)
        exit_reasons = pd.Series("", index=data.index)
        
        # Warmup period
        warmup = max(N, M, ema_len, atr_len) + 1
        
        # Simulate bar by bar (vectorized where possible, but exits need state)
        for i in range(warmup, len(data)):
            current_date = data.index[i]
            current_close = close.iloc[i]
            current_high = high.iloc[i]
            current_low = low.iloc[i]
            
            # Previous bar's indicator values (no lookahead)
            prev_dh = prev_donchian_high.iloc[i]
            prev_dl = prev_donchian_low.iloc[i]
            prev_ema_val = prev_ema.iloc[i]
            prev_atr_val = prev_atr.iloc[i]
            current_atr = atr.iloc[i]
            
            # Skip if indicators not ready
            if pd.isna(prev_dh) or pd.isna(prev_dl) or pd.isna(prev_atr_val):
                continue
            
            # Check cooldown period
            in_cooldown = False
            if state.cooldown_until is not None:
                if current_date < state.cooldown_until:
                    in_cooldown = True
                else:
                    state.cooldown_until = None
            
            if state.in_position:
                # Update highest since entry for trailing stop
                state.highest_since_entry = max(state.highest_since_entry, current_high)
                
                # Check exit conditions (using previous bar's indicators)
                exit_signal = False
                exit_reason = ExitReason.NONE
                
                # 1) Donchian Low Break
                # Exit when current close breaks below previous bar's Donchian Low
                # This uses the standard Donchian exit: today's close < yesterday's M-day low
                if current_close < prev_dl:
                    exit_signal = True
                    exit_reason = ExitReason.DONCHIAN_LOW
                
                # 2) ATR Initial Stop
                if not exit_signal and current_low <= state.initial_stop:
                    exit_signal = True
                    exit_reason = ExitReason.ATR_STOP
                
                # 3) Chandelier Trailing Stop
                if not exit_signal:
                    trail_stop = state.highest_since_entry - k_trail * current_atr
                    if current_low <= trail_stop:
                        exit_signal = True
                        exit_reason = ExitReason.CHANDELIER
                
                if exit_signal:
                    # Exit on this bar (signal was from previous bar check)
                    signals.iloc[i] = 0.0
                    state.in_position = False
                    state.exit_reason = exit_reason
                    exit_reasons.iloc[i] = exit_reason.value
                    
                    # Set cooldown
                    if cooldown_days > 0:
                        state.cooldown_until = current_date + pd.Timedelta(days=cooldown_days)
                else:
                    # Stay in position
                    signals.iloc[i] = float(state.position_size)
                    position_sizes.iloc[i] = state.position_size
            else:
                # Not in position - check entry conditions
                if not in_cooldown:
                    # Trend filter: close > EMA (using previous bar's EMA for comparison)
                    # This avoids lookahead - we use prev EMA to decide if trend is up
                    trend_ok = current_close > prev_ema_val
                    
                    # Entry: current close breaks above previous Donchian High
                    # This is the standard Donchian breakout: today's close > yesterday's N-day high
                    # Signal generated on bar i, will be executed on bar i+1 (next open)
                    entry_signal = current_close > prev_dh
                    
                    if trend_ok and entry_signal:
                        # Calculate position size based on volatility targeting
                        pos_size = 1.0
                        if target_vol is not None and current_atr > 0:
                            est_vol = current_atr / current_close
                            if est_vol > 0:
                                pos_size = target_vol / est_vol
                                pos_size = max(min_lev, min(max_lev, pos_size))
                        
                        # Enter position
                        state.in_position = True
                        state.entry_date = current_date
                        state.entry_price = current_close  # Will be executed at next open
                        state.initial_stop = current_close - k_stop * current_atr
                        state.highest_since_entry = current_high
                        state.atr_at_entry = current_atr
                        state.position_size = pos_size
                        
                        signals.iloc[i] = float(pos_size)
                        position_sizes.iloc[i] = pos_size
        
        # Add position sizes to indicators
        self._indicators["position_size"] = position_sizes
        self._indicators["exit_reason"] = exit_reasons
        
        self._signals = signals
        return signals
    
    def _calculate_atr(self, data: pd.DataFrame, period: int) -> pd.Series:
        """
        Calculate Average True Range using Wilder's smoothing.
        
        True Range = max(
            High - Low,
            abs(High - Previous Close),
            abs(Low - Previous Close)
        )
        
        ATR = Wilder's smoothed average of True Range
        """
        high = data["high"]
        low = data["low"]
        close = data["close"]
        
        prev_close = close.shift(1)
        
        tr1 = high - low
        tr2 = abs(high - prev_close)
        tr3 = abs(low - prev_close)
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # Wilder's smoothing (equivalent to EMA with alpha = 1/period)
        atr = true_range.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        
        return atr
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Return strategy information for documentation."""
        return {
            "name": "TrendFilteredDonchianATR",
            "type": "Trend Following / Breakout",
            "direction": "Long-Only",
            "timeframe": "Daily",
            "description": (
                "Combines EMA trend filter with Donchian Channel breakout entry "
                "and multiple exit mechanisms (Donchian low, ATR stop, Chandelier trailing stop). "
                "Includes volatility-targeted position sizing and cooldown period."
            ),
            "entry_logic": (
                "Enter long when: (1) Close > EMA(ema_length), and "
                "(2) Previous Close > Previous DonchianHigh(N). "
                "Execute on next bar's open."
            ),
            "exit_logic": (
                "Exit when any condition met: "
                "(1) Close < DonchianLow(M), "
                "(2) Low <= Initial Stop (Entry - k_stop * ATR), "
                "(3) Low <= Trailing Stop (HighestSinceEntry - k_trail * ATR). "
                "Execute on next bar's open."
            ),
            "position_sizing": (
                "Volatility targeting: position_size = target_vol / (ATR/Close), "
                "clamped to [min_leverage, max_leverage]. "
                "Set target_vol=None to use fixed sizing."
            ),
            "cost_assumption": (
                "Uses project cost model. Default: $1/trade + 0.05% slippage. "
                "Costs NOT hardcoded in strategy."
            ),
            "execution_assumption": (
                "Signals generated on bar T execute on bar T+1 open. "
                "No intrabar execution to prevent lookahead."
            ),
            "parameters": self.params,
        }


# Convenience alias
DonchianATRStrategy = TrendFilteredDonchianATRStrategy

