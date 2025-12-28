# Backtest Results Summary

*Generated: 2025-12-26 21:25:57*

## Summary Statistics

- **Total Strategies Tested**: 1
- **Total Parameter Combinations**: 8
- **In-Sample Results**: 4
- **Out-of-Sample Results**: 4

## Top Performers (Out-of-Sample)

### By Sharpe Ratio

| Strategy | Parameters | Sharpe | Ann. Return | Max DD | Trades |
|----------|------------|--------|-------------|--------|--------|
| MACrossoverStrategy | {'short_window': 10, 'long_window': 50, 'ma_typ... | 0.15 | 1.2% | 28.9% | 30 |
| MACrossoverStrategy | {'short_window': 5, 'long_window': 30, 'ma_type... | 0.09 | -0.1% | 27.3% | 44 |
| MACrossoverStrategy | {'short_window': 5, 'long_window': 50, 'ma_type... | 0.08 | -0.3% | 29.6% | 38 |
| MACrossoverStrategy | {'short_window': 10, 'long_window': 30, 'ma_typ... | -0.11 | -3.7% | 36.1% | 42 |

### By Annualized Return

| Strategy | Parameters | Ann. Return | Sharpe | Max DD | Trades |
|----------|------------|-------------|--------|--------|--------|
| MACrossoverStrategy | {'short_window': 10, 'long_window': 50, 'ma_typ... | 1.2% | 0.15 | 28.9% | 30 |
| MACrossoverStrategy | {'short_window': 5, 'long_window': 30, 'ma_type... | -0.1% | 0.09 | 27.3% | 44 |
| MACrossoverStrategy | {'short_window': 5, 'long_window': 50, 'ma_type... | -0.3% | 0.08 | 29.6% | 38 |
| MACrossoverStrategy | {'short_window': 10, 'long_window': 30, 'ma_typ... | -3.7% | -0.11 | 36.1% | 42 |

## In-Sample vs Out-of-Sample Comparison

| Strategy | IS Sharpe | OOS Sharpe | IS Return | OOS Return |
|----------|-----------|------------|-----------|------------|
| MACrossoverStrategy | -0.26 | 0.05 | -3.8% | -0.7% |

## Notes and Warnings

- All metrics calculated with risk-free rate = 0%
- Transaction costs included in all calculations
- Past performance does not guarantee future results
- Be cautious of strategies with significantly better IS vs OOS performance
