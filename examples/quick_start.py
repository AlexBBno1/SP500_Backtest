"""
Quick Start Example: S&P 500 Backtest Research Framework

This example demonstrates the basic usage of the framework:
1. Fetch market data
2. Create and run a single backtest
3. Run parameter grid search
4. Generate reports
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.fetcher import DataFetcher
from src.strategies import MACrossoverStrategy, RSIStrategy, MACDStrategy
from src.backtester.engine import run_backtest, BacktestEngine
from src.cost.models import SimpleCostModel
from src.config import DataConfig, BacktestConfig, SplitConfig
from src.research.grid_search import GridSearch
from src.evaluation.report import ReportGenerator


def example_1_single_backtest():
    """Example 1: Run a single backtest with specific parameters."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Single Backtest")
    print("="*60)
    
    # 1. Fetch data
    print("\n1. Fetching SPY data...")
    fetcher = DataFetcher()
    data, metadata = fetcher.fetch(
        symbol="SPY",
        start_date="2010-01-01",
        end_date="2023-12-31"
    )
    print(f"   Loaded {len(data)} days of data")
    print(f"   From: {data.index[0].date()} to {data.index[-1].date()}")
    
    # 2. Create strategy
    print("\n2. Creating MA Crossover strategy...")
    strategy = MACrossoverStrategy({
        "short_window": 10,
        "long_window": 30,
        "ma_type": "sma"
    })
    print(f"   Strategy: {strategy}")
    
    # 3. Run backtest
    print("\n3. Running backtest...")
    result = run_backtest(
        data=data,
        strategy=strategy,
        initial_capital=100000,
        commission=1.0,
        slippage_pct=0.0005,
        allow_short=True
    )
    
    # 4. Display results
    print("\n4. Results:")
    print("-"*40)
    metrics = result.metrics
    print(f"   Total Return:      {metrics['total_return']:.2%}")
    print(f"   Annualized Return: {metrics['annualized_return']:.2%}")
    print(f"   Sharpe Ratio:      {metrics['sharpe_ratio']:.2f}")
    print(f"   Sortino Ratio:     {metrics['sortino_ratio']:.2f}")
    print(f"   Max Drawdown:      {metrics['max_drawdown']:.2%}")
    print(f"   Number of Trades:  {metrics['num_trades']}")
    print(f"   Win Rate:          {metrics['win_rate']:.1%}")
    print(f"   Total Costs:       ${metrics.get('total_costs', 0):.2f}")
    
    return result


def example_2_compare_strategies():
    """Example 2: Compare multiple strategies."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Compare Multiple Strategies")
    print("="*60)
    
    # Fetch data once
    fetcher = DataFetcher()
    data, _ = fetcher.fetch(symbol="SPY", start_date="2015-01-01", end_date="2023-12-31")
    
    # Define strategies to compare
    strategies = [
        ("MA Crossover (10/30)", MACrossoverStrategy({"short_window": 10, "long_window": 30})),
        ("MA Crossover (20/50)", MACrossoverStrategy({"short_window": 20, "long_window": 50})),
        ("RSI (14)", RSIStrategy({"rsi_period": 14, "oversold": 30, "overbought": 70})),
        ("MACD", MACDStrategy({"fast_period": 12, "slow_period": 26, "signal_period": 9})),
    ]
    
    print("\nComparing strategies...")
    print("-"*80)
    print(f"{'Strategy':<25} {'Return':>10} {'Sharpe':>8} {'Max DD':>10} {'Trades':>8}")
    print("-"*80)
    
    for name, strategy in strategies:
        result = run_backtest(data, strategy, commission=1.0, slippage_pct=0.0005)
        m = result.metrics
        print(f"{name:<25} {m['total_return']:>9.1%} {m['sharpe_ratio']:>8.2f} "
              f"{m['max_drawdown']:>9.1%} {m['num_trades']:>8}")


def example_3_grid_search():
    """Example 3: Parameter grid search with IS/OOS split."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Grid Search with IS/OOS Validation")
    print("="*60)
    
    # Fetch full data
    fetcher = DataFetcher()
    data, _ = fetcher.fetch(symbol="SPY", start_date="2008-01-01", end_date="2023-12-31")
    
    # Configure split
    split_config = SplitConfig(
        in_sample_start="2008-01-01",
        in_sample_end="2018-12-31"
    )
    
    # Configure cost model
    cost_model = SimpleCostModel(commission_per_trade=1.0, slippage_pct=0.0005)
    
    # Run grid search
    print("\nRunning grid search on MA Crossover...")
    print(f"In-Sample: 2008-2018, Out-of-Sample: 2019-2023")
    
    searcher = GridSearch(
        data=data,
        strategy_class=MACrossoverStrategy,
        cost_model=cost_model,
        split_config=split_config
    )
    
    # Use smaller grid for demo
    param_grid = {
        "short_window": [5, 10, 20],
        "long_window": [30, 50, 100],
        "ma_type": ["sma"]
    }
    
    results = searcher.run(param_grid=param_grid, show_progress=True)
    
    # Print summary
    searcher.print_summary(top_n=5)
    
    # Get best parameters
    best = searcher.get_best_params(metric="sharpe_ratio", period="out_of_sample")
    print(f"\nBest parameters (OOS Sharpe): {best}")
    
    return results


def example_4_generate_report():
    """Example 4: Generate reports from results."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Generate Reports")
    print("="*60)
    
    # Run quick grid search
    fetcher = DataFetcher()
    data, _ = fetcher.fetch(symbol="SPY", start_date="2010-01-01", end_date="2023-12-31")
    
    split_config = SplitConfig(in_sample_end="2018-12-31")
    cost_model = SimpleCostModel()
    
    # Search with small grid
    searcher = GridSearch(
        data=data,
        strategy_class=MACrossoverStrategy,
        cost_model=cost_model,
        split_config=split_config
    )
    
    param_grid = {
        "short_window": [5, 10],
        "long_window": [30, 50],
        "ma_type": ["sma"]
    }
    
    results = searcher.run(param_grid=param_grid, show_progress=False)
    
    # Convert to long format for reports
    result_rows = []
    for r in results:
        result_rows.extend(r.to_is_oos_dicts())
    
    # Generate reports
    report_gen = ReportGenerator()
    
    csv_path = report_gen.save_results_csv(result_rows, "example_results.csv")
    print(f"\n[OK] CSV saved: {csv_path}")
    
    md_path = report_gen.generate_summary_markdown(result_rows, filename="example_summary.md")
    print(f"[OK] Markdown saved: {md_path}")
    
    html_path = report_gen.generate_html_report(result_rows, filename="example_report.html")
    print(f"[OK] HTML saved: {html_path}")


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print("S&P 500 BACKTEST RESEARCH FRAMEWORK - QUICK START")
    print("="*60)
    
    try:
        # Example 1: Single backtest
        example_1_single_backtest()
        
        # Example 2: Compare strategies
        example_2_compare_strategies()
        
        # Example 3: Grid search (takes a bit longer)
        example_3_grid_search()
        
        # Example 4: Generate reports
        example_4_generate_report()
        
        print("\n" + "="*60)
        print("All examples completed successfully!")
        print("="*60)
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())


