"""
Test script for TrendFilteredDonchianATR strategy.

Runs single backtest and grid search with IS/OOS validation.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data.fetcher import DataFetcher
from src.strategies import TrendFilteredDonchianATRStrategy
from src.backtester.engine import run_backtest, BacktestEngine
from src.cost.models import SimpleCostModel
from src.config import DataConfig, BacktestConfig, SplitConfig
from src.research.grid_search import GridSearch
from src.evaluation.report import ReportGenerator


def run_single_backtest():
    """Run single backtest with default parameters."""
    print("\n" + "="*70)
    print("SINGLE BACKTEST: TrendFilteredDonchianATR Strategy")
    print("="*70)
    
    # Fetch data
    print("\n1. Fetching SPY data (2008-2023)...")
    fetcher = DataFetcher()
    data, metadata = fetcher.fetch(
        symbol="SPY",
        start_date="2008-01-01",
        end_date="2023-12-31"
    )
    print(f"   Loaded {len(data)} days of data")
    print(f"   From: {data.index[0].date()} to {data.index[-1].date()}")
    print(f"   Source: {metadata['data_source']}")
    
    # Create strategy with default params
    print("\n2. Creating TrendFilteredDonchianATR strategy...")
    strategy = TrendFilteredDonchianATRStrategy({
        "donchian_entry_window": 50,
        "donchian_exit_window": 20,
        "ema_length": 200,
        "atr_length": 14,
        "k_stop": 2.0,
        "k_trail": 3.0,
        "cooldown_days": 5,
        "target_vol": 0.01,  # 1% daily vol target
    })
    print(f"   Strategy: {strategy}")
    
    # Create cost model
    cost_model = SimpleCostModel(
        commission_per_trade=1.0,
        slippage_pct=0.0005  # 0.05%
    )
    print(f"   Cost Model: {cost_model}")
    
    # Run backtest
    print("\n3. Running backtest...")
    result = run_backtest(
        data=data,
        strategy=strategy,
        initial_capital=100000,
        commission=1.0,
        slippage_pct=0.0005,
        allow_short=False  # Long-only strategy
    )
    
    # Display results
    print("\n4. Results:")
    print("-"*50)
    m = result.metrics
    print(f"   Total Return:       {m.get('total_return', 0):.2%}")
    print(f"   Annualized Return:  {m.get('annualized_return', 0):.2%}")
    print(f"   CAGR:               {m.get('cagr', 0):.2%}")
    print(f"   Sharpe Ratio:       {m.get('sharpe_ratio', 0):.2f}")
    print(f"   Sortino Ratio:      {m.get('sortino_ratio', 0):.2f}")
    print(f"   Max Drawdown:       {m.get('max_drawdown', 0):.2%}")
    print(f"   Volatility:         {m.get('volatility', 0):.2%}")
    print(f"   Number of Trades:   {m.get('num_trades', 0)}")
    print(f"   Win Rate:           {m.get('win_rate', 0):.1%}")
    print(f"   Profit Factor:      {m.get('profit_factor', 0):.2f}")
    print(f"   Total Costs:        ${m.get('total_costs', 0):.2f}")
    
    return result


def run_is_oos_backtest():
    """Run separate In-Sample and Out-of-Sample backtests."""
    print("\n" + "="*70)
    print("IN-SAMPLE / OUT-OF-SAMPLE VALIDATION")
    print("="*70)
    
    fetcher = DataFetcher()
    
    # In-Sample: 2008-2018
    print("\n1. In-Sample Period (2008-01-01 to 2018-12-31)...")
    is_data, _ = fetcher.fetch(symbol="SPY", start_date="2008-01-01", end_date="2018-12-31")
    
    # Out-of-Sample: 2019-2023
    print("2. Out-of-Sample Period (2019-01-01 to 2023-12-31)...")
    oos_data, _ = fetcher.fetch(symbol="SPY", start_date="2019-01-01", end_date="2023-12-31")
    
    # Same strategy for both
    strategy_params = {
        "donchian_entry_window": 50,
        "donchian_exit_window": 20,
        "ema_length": 200,
        "atr_length": 14,
        "k_stop": 2.0,
        "k_trail": 3.0,
        "cooldown_days": 5,
    }
    
    # Run IS backtest
    print("\n3. Running In-Sample backtest...")
    is_strategy = TrendFilteredDonchianATRStrategy(strategy_params)
    is_result = run_backtest(is_data, is_strategy, allow_short=False)
    
    # Run OOS backtest
    print("4. Running Out-of-Sample backtest...")
    oos_strategy = TrendFilteredDonchianATRStrategy(strategy_params)
    oos_result = run_backtest(oos_data, oos_strategy, allow_short=False)
    
    # Display comparison
    print("\n5. IS vs OOS Comparison:")
    print("-"*70)
    print(f"{'Metric':<25} {'In-Sample':>15} {'Out-of-Sample':>15} {'Diff':>12}")
    print("-"*70)
    
    is_m = is_result.metrics
    oos_m = oos_result.metrics
    
    metrics_to_compare = [
        ("Annualized Return", "annualized_return", True),
        ("Sharpe Ratio", "sharpe_ratio", False),
        ("Sortino Ratio", "sortino_ratio", False),
        ("Max Drawdown", "max_drawdown", True),
        ("Volatility", "volatility", True),
        ("Number of Trades", "num_trades", False),
        ("Win Rate", "win_rate", True),
    ]
    
    for label, key, is_pct in metrics_to_compare:
        is_val = is_m.get(key, 0)
        oos_val = oos_m.get(key, 0)
        diff = oos_val - is_val if not is_pct else (oos_val - is_val)
        
        if is_pct:
            print(f"{label:<25} {is_val:>14.1%} {oos_val:>14.1%} {diff:>+11.1%}")
        else:
            print(f"{label:<25} {is_val:>15.2f} {oos_val:>15.2f} {diff:>+12.2f}")
    
    print("-"*70)
    
    # Overfitting check
    if is_m.get('sharpe_ratio', 0) > 0 and oos_m.get('sharpe_ratio', 0) > 0:
        sharpe_ratio = is_m['sharpe_ratio'] / oos_m['sharpe_ratio']
        if sharpe_ratio > 2.0:
            print("\n[!] WARNING: Potential overfitting detected!")
            print(f"   IS Sharpe / OOS Sharpe = {sharpe_ratio:.2f} (threshold: 2.0)")
        else:
            print(f"\n[OK] Overfitting check passed (IS/OOS Sharpe ratio: {sharpe_ratio:.2f})")
    
    return is_result, oos_result


def run_grid_search():
    """Run parameter grid search with IS/OOS validation."""
    print("\n" + "="*70)
    print("GRID SEARCH: TrendFilteredDonchianATR Strategy")
    print("="*70)
    
    # Fetch full data
    print("\n1. Fetching full data range...")
    fetcher = DataFetcher()
    data, _ = fetcher.fetch(symbol="SPY", start_date="2008-01-01", end_date="2023-12-31")
    print(f"   Loaded {len(data)} days")
    
    # Configure split
    split_config = SplitConfig(
        in_sample_start="2008-01-01",
        in_sample_end="2018-12-31"
    )
    
    # Cost model
    cost_model = SimpleCostModel(commission_per_trade=1.0, slippage_pct=0.0005)
    
    # Create grid search
    print("\n2. Setting up grid search...")
    searcher = GridSearch(
        data=data,
        strategy_class=TrendFilteredDonchianATRStrategy,
        cost_model=cost_model,
        split_config=split_config
    )
    
    # Smaller grid for quick test
    param_grid = {
        "donchian_entry_window": [20, 50],
        "donchian_exit_window": [10, 20],
        "ema_length": [200],
        "atr_length": [14],
        "k_stop": [2.0, 3.0],
        "k_trail": [3.0, 4.0],
        "cooldown_days": [0, 5],
    }
    
    total_combos = 1
    for v in param_grid.values():
        total_combos *= len(v)
    print(f"   Testing {total_combos} parameter combinations...")
    
    # Run search
    print("\n3. Running grid search...")
    results = searcher.run(param_grid=param_grid, show_progress=True)
    
    # Print summary
    searcher.print_summary(top_n=5)
    
    # Save results
    print("\n4. Saving results...")
    result_rows = []
    for r in results:
        result_rows.extend(r.to_is_oos_dicts())
    
    report_gen = ReportGenerator()
    csv_path = report_gen.save_results_csv(result_rows, "donchian_atr_results.csv")
    print(f"   CSV saved: {csv_path}")
    
    md_path = report_gen.generate_summary_markdown(
        result_rows, 
        title="TrendFilteredDonchianATR Grid Search Results",
        filename="donchian_atr_summary.md"
    )
    print(f"   Markdown saved: {md_path}")
    
    return results


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("TrendFilteredDonchianATR STRATEGY - FULL VALIDATION")
    print("="*70)
    print("\nThis script will:")
    print("  1. Run a single backtest with default parameters")
    print("  2. Run separate In-Sample / Out-of-Sample backtests")
    print("  3. Run a grid search over key parameters")
    print("  4. Save results to CSV and Markdown reports")
    
    try:
        # Single backtest
        single_result = run_single_backtest()
        
        # IS/OOS validation
        is_result, oos_result = run_is_oos_backtest()
        
        # Grid search
        grid_results = run_grid_search()
        
        print("\n" + "="*70)
        print("ALL TESTS COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nResults saved to:")
        print("  - results/donchian_atr_results.csv")
        print("  - reports/donchian_atr_summary.md")
        
        return 0
        
    except Exception as e:
        print(f"\n[X] Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())



