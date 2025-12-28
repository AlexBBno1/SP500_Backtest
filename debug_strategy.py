"""
Debug script to check TrendFilteredDonchianATR signals.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from src.data.fetcher import DataFetcher
from src.strategies import TrendFilteredDonchianATRStrategy


def debug_signals():
    """Debug signal generation."""
    print("Fetching data...")
    fetcher = DataFetcher()
    data, _ = fetcher.fetch(symbol="SPY", start_date="2010-01-01", end_date="2015-12-31")
    print(f"Data rows: {len(data)}")
    
    # Use shorter EMA for more signals
    strategy = TrendFilteredDonchianATRStrategy({
        "donchian_entry_window": 20,
        "donchian_exit_window": 10,
        "ema_length": 50,  # Shorter EMA
        "atr_length": 14,
        "k_stop": 2.0,
        "k_trail": 3.0,
        "cooldown_days": 0,  # No cooldown
    })
    
    print(f"\nStrategy: {strategy}")
    print(f"Warmup period: {max(20, 50, 14) + 1} days")
    
    signals = strategy.generate_signals(data)
    indicators = strategy.get_indicators()
    
    print(f"\nSignal statistics:")
    print(f"  Total signals: {len(signals)}")
    print(f"  Long signals (1): {(signals == 1).sum()}")
    print(f"  Flat signals (0): {(signals == 0).sum()}")
    print(f"  Unique values: {signals.unique()}")
    
    # Check signal transitions
    signal_changes = signals.diff().fillna(0)
    entries = (signal_changes == 1).sum()
    exits = (signal_changes == -1).sum()
    print(f"\nSignal transitions:")
    print(f"  Entries (0->1): {entries}")
    print(f"  Exits (1->0): {exits}")
    
    # Check indicators
    print(f"\nIndicator sample (around warmup end):")
    sample_start = 60
    sample_end = 70
    sample_cols = ['close', 'ema', 'donchian_high', 'prev_donchian_high', 'atr']
    available_cols = [c for c in sample_cols if c in indicators.columns]
    print(indicators[available_cols].iloc[sample_start:sample_end].to_string())
    
    # Check trend filter
    print(f"\nTrend filter (Close > EMA):")
    close = data['close']
    ema = indicators['ema']
    prev_ema = ema.shift(1)
    trend_ok = close > prev_ema
    print(f"  Days with Close > EMA: {trend_ok.sum()}")
    print(f"  Days after warmup with trend OK: {trend_ok.iloc[51:].sum()}")
    
    # Check entry condition
    print(f"\nEntry condition (prev_close > prev_donchian_high):")
    prev_close = close.shift(1)
    prev_dh = indicators['prev_donchian_high']
    entry_cond = prev_close > prev_dh
    print(f"  Days with entry condition met: {entry_cond.sum()}")
    
    # Combined
    combined = trend_ok & entry_cond
    print(f"\nCombined (trend OK AND entry condition):")
    print(f"  Days meeting both: {combined.sum()}")
    
    # Show some potential entry points
    if combined.sum() > 0:
        entry_points = combined[combined].head(10)
        print(f"\nFirst 10 potential entry points:")
        for date in entry_points.index:
            idx = data.index.get_loc(date)
            print(f"  {date.date()}: Close={close.iloc[idx]:.2f}, "
                  f"PrevEMA={prev_ema.iloc[idx]:.2f}, "
                  f"PrevDH={prev_dh.iloc[idx]:.2f}")
    
    return signals, indicators


if __name__ == "__main__":
    debug_signals()



