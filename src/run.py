"""
CLI entry point for the S&P 500 Backtest Research Framework.

Usage:
    python -m src.run --symbol SPY --start 2008-01-01 --end today
    python -m src.run research --strategy ma_crossover
    python -m src.run backtest --strategy rsi --params '{"rsi_period": 14}'
"""

import click
import json
from datetime import date
from pathlib import Path
import pandas as pd

from .config import (
    Config, DataConfig, BacktestConfig, CostConfig, 
    SplitConfig, ResearchConfig, RESULTS_DIR, REPORTS_DIR
)
from .data.fetcher import DataFetcher
from .strategies import get_strategy, list_strategies, STRATEGY_REGISTRY
from .backtester.engine import BacktestEngine, run_backtest
from .cost.models import SimpleCostModel, create_cost_model
from .research.grid_search import GridSearch, run_multi_strategy_search
from .research.optimizer import run_search
from .evaluation.report import ReportGenerator
from .evaluation.research_report import write_research_report


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """
    S&P 500 Backtest Research Framework
    
    A Python-based backtesting platform for researching S&P 500 trading strategies.
    """
    pass


@cli.command()
@click.option('--symbol', default='SPY', help='Symbol to fetch (default: SPY)')
@click.option('--start', default='2008-01-01', help='Start date (YYYY-MM-DD)')
@click.option('--end', default='today', help='End date (YYYY-MM-DD or "today")')
@click.option('--force-refresh', is_flag=True, help='Force refresh from source')
@click.option('--cache-info', is_flag=True, help='Show cache information')
def data(symbol, start, end, force_refresh, cache_info):
    """Fetch and manage market data."""
    config = DataConfig(
        symbol=symbol,
        start_date=start,
        end_date=end
    )
    fetcher = DataFetcher(config)
    
    if cache_info:
        info = fetcher.get_cache_info()
        click.echo(f"\nCache Information:")
        click.echo(f"  Directory: {info['cache_dir']}")
        click.echo(f"  Entries: {info['total_entries']}")
        click.echo(f"  Total Size: {info['total_size_mb']:.2f} MB")
        
        if info['entries']:
            click.echo("\nCached Data:")
            for entry in info['entries']:
                click.echo(f"  - {entry['symbol']}: {entry['start_date']} to {entry['end_date']}")
        return
    
    click.echo(f"Fetching {symbol} data from {start} to {end}...")
    
    try:
        data_df, metadata = fetcher.fetch(force_refresh=force_refresh)
        
        click.echo(f"\n[OK] Data fetched successfully!")
        click.echo(f"  Source: {metadata['data_source']}")
        click.echo(f"  From Cache: {metadata['from_cache']}")
        click.echo(f"  Rows: {metadata['rows']}")
        click.echo(f"  Date Range: {data_df.index[0].date()} to {data_df.index[-1].date()}")
        
        if metadata.get('cleaning_report'):
            report = metadata['cleaning_report']
            if report.get('issues_fixed'):
                click.echo(f"  Cleaning: {len(report['issues_fixed'])} issues fixed")
    
    except Exception as e:
        click.echo(f"[X] Error fetching data: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.option('--strategy', '-s', required=True, help='Strategy name')
@click.option('--params', '-p', default='{}', help='Strategy parameters (JSON)')
@click.option('--symbol', default='SPY', help='Symbol to backtest')
@click.option('--start', default='2008-01-01', help='Start date')
@click.option('--end', default='today', help='End date')
@click.option('--capital', default=100000.0, help='Initial capital')
@click.option('--commission', default=1.0, help='Commission per trade')
@click.option('--slippage', default=0.0005, help='Slippage percentage')
@click.option('--no-short', is_flag=True, help='Disable short selling')
@click.option('--output', '-o', default=None, help='Output file for results')
def backtest(strategy, params, symbol, start, end, capital, commission, slippage, no_short, output):
    """Run a single backtest with specified parameters."""
    # Parse parameters
    try:
        params_dict = json.loads(params)
    except json.JSONDecodeError as e:
        click.echo(f"[X] Invalid JSON for params: {e}", err=True)
        raise click.Abort()
    
    # Get strategy class
    try:
        strategy_class = get_strategy(strategy)
    except ValueError as e:
        click.echo(f"[X] {e}", err=True)
        click.echo(f"Available strategies: {', '.join(list_strategies())}")
        raise click.Abort()
    
    click.echo(f"\nRunning backtest: {strategy}")
    click.echo(f"  Symbol: {symbol}")
    click.echo(f"  Period: {start} to {end}")
    click.echo(f"  Parameters: {params_dict}")
    
    # Fetch data
    data_config = DataConfig(symbol=symbol, start_date=start, end_date=end)
    fetcher = DataFetcher(data_config)
    
    try:
        data_df, _ = fetcher.fetch()
    except Exception as e:
        click.echo(f"[X] Failed to fetch data: {e}", err=True)
        raise click.Abort()
    
    # Create strategy
    strategy_instance = strategy_class(params_dict)
    
    # Create cost model
    cost_model = SimpleCostModel(
        commission_per_trade=commission,
        slippage_pct=slippage
    )
    
    # Create backtest config
    config = BacktestConfig(
        initial_capital=capital,
        allow_short=not no_short,
        execution_price="next_open",
        signal_lag=0,
    )
    
    # Run backtest
    click.echo("\nRunning simulation...")
    
    engine = BacktestEngine(
        data=data_df,
        strategy=strategy_instance,
        cost_model=cost_model,
        config=config
    )
    
    result = engine.run()
    
    # Display results
    click.echo("\n" + "="*50)
    click.echo("BACKTEST RESULTS")
    click.echo("="*50)
    
    metrics = result.metrics
    
    click.echo(f"\n[Performance Metrics]")
    click.echo(f"  Total Return:      {metrics.get('total_return', 0):.2%}")
    click.echo(f"  Annualized Return: {metrics.get('annualized_return', 0):.2%}")
    click.echo(f"  Sharpe Ratio:      {metrics.get('sharpe_ratio', 0):.2f}")
    click.echo(f"  Sortino Ratio:     {metrics.get('sortino_ratio', 0):.2f}")
    click.echo(f"  Max Drawdown:      {metrics.get('max_drawdown', 0):.2%}")
    click.echo(f"  Volatility:        {metrics.get('volatility', 0):.2%}")
    
    click.echo(f"\n[Trade Statistics]")
    click.echo(f"  Number of Trades:  {metrics.get('num_trades', 0)}")
    click.echo(f"  Win Rate:          {metrics.get('win_rate', 0):.1%}")
    click.echo(f"  Profit Factor:     {metrics.get('profit_factor', 0):.2f}")
    click.echo(f"  Avg Holding (days):{metrics.get('avg_holding_period', 0):.1f}")
    
    click.echo(f"\n[Costs]")
    click.echo(f"  Total Commission:  ${metrics.get('total_commission', 0):.2f}")
    click.echo(f"  Total Slippage:    ${metrics.get('total_slippage', 0):.2f}")
    click.echo(f"  Cost Drag:         {metrics.get('cost_drag', 0):.2%}")
    
    # Save results if output specified
    if output:
        output_path = Path(output)
        results_dict = result.to_dict()
        
        if output_path.suffix == '.json':
            with open(output_path, 'w') as f:
                json.dump(results_dict, f, indent=2, default=str)
        else:
            pd.DataFrame([metrics]).to_csv(output_path, index=False)
        
        click.echo(f"\n[OK] Results saved to {output}")


@cli.command()
@click.option('--strategy', '-s', multiple=True, help='Strategy to test (can specify multiple)')
@click.option('--all-strategies', is_flag=True, help='Test all available strategies')
@click.option('--symbol', default='SPY', help='Symbol to backtest')
@click.option('--is-end', default='2018-12-31', help='In-sample end date (default fixed: 2018-12-31)')
@click.option('--capital', default=100000.0, help='Initial capital')
@click.option('--cost-model', type=click.Choice(['simple', 'percentage', 'futures'], case_sensitive=False), default='simple', help='Cost model type')
@click.option('--fee-per-trade', default=1.0, help='Fee per trade (USD)')
@click.option('--slippage-bps', default=5.0, help='Slippage in bps for SPY (e.g. 5 = 0.05%)')
@click.option('--slippage-ticks', default=1.0, help='Slippage in ticks for ES (futures model)')
@click.option('--no-short', is_flag=True, help='Disable short selling')
@click.option('--search-mode', type=click.Choice(['random', 'grid'], case_sensitive=False), default='random', help='Search mode')
@click.option('--n-samples', default=5000, help='Random search samples (IS-only optimization)')
@click.option('--seed', default=42, help='Random seed')
@click.option('--max-combinations', default=1000, help='Max grid combinations (safety cap)')
@click.option('--grid-include-sizer', is_flag=True, help='Include PositionSizer params in grid search (can explode space)')
@click.option('--top-n', default=50, help='Top N rows to export by IS score')
@click.option('--output-all', default='results_all.csv', help='Output CSV (all rows)')
@click.option('--output-top', default='results_top.csv', help='Output CSV (top by IS score)')
@click.option('--output-oos-pass', default='results_oos_pass.csv', help='Output CSV (OOS pass subset)')
@click.option('--output-report', default='research_report.md', help='Output report filename (markdown)')
def research(
    strategy,
    all_strategies,
    symbol,
    is_end,
    capital,
    cost_model,
    fee_per_trade,
    slippage_bps,
    slippage_ticks,
    no_short,
    search_mode,
    n_samples,
    seed,
    max_combinations,
    grid_include_sizer,
    top_n,
    output_all,
    output_top,
    output_oos_pass,
    output_report,
):
    """Run strategy parameter search with fixed IS/OOS validation (random/grid)."""
    
    # Determine strategies to test
    if all_strategies:
        strategies_to_test = list(STRATEGY_REGISTRY.values())
    elif strategy:
        strategies_to_test = []
        for s in strategy:
            try:
                strategies_to_test.append(get_strategy(s))
            except ValueError as e:
                click.echo(f"[X] {e}", err=True)
                raise click.Abort()
    else:
        click.echo("[X] Please specify strategies with --strategy or use --all-strategies")
        raise click.Abort()
    
    click.echo(f"\n{'='*60}")
    click.echo("S&P 500 BACKTEST RESEARCH")
    click.echo('='*60)
    click.echo(f"\nStrategies: {[s.__name__ for s in strategies_to_test]}")
    click.echo(f"Symbol: {symbol}")
    click.echo(f"In-Sample End: {is_end}")
    click.echo(f"Search Mode: {search_mode}")
    click.echo(f"Max Grid Combinations: {max_combinations}")
    click.echo(f"Random Samples: {n_samples} (seed={seed})")
    
    # Fetch data
    click.echo("\nFetching data...")
    data_config = DataConfig(symbol=symbol, start_date='2008-01-01', end_date='today')
    fetcher = DataFetcher(data_config)
    
    try:
        data_df, metadata = fetcher.fetch()
        click.echo(f"  [OK] {len(data_df)} rows loaded")
    except Exception as e:
        click.echo(f"[X] Failed to fetch data: {e}", err=True)
        raise click.Abort()
    
    # Create cost model (must be enabled: fee + slippage)
    if str(cost_model).lower() == "simple":
        slippage_pct = float(slippage_bps) / 10000.0
        cost_model_obj = SimpleCostModel(
            commission_per_trade=float(fee_per_trade),
            slippage_pct=slippage_pct,
        )
    elif str(cost_model).lower() == "percentage":
        # Commission as 0, slippage as bps (still slippage enabled)
        cost_model_obj = create_cost_model("percentage", commission_pct=0.0, slippage_pct=float(slippage_bps) / 10000.0)
    else:
        cost_model_obj = create_cost_model("futures", commission_per_contract=float(fee_per_trade), slippage_ticks=float(slippage_ticks))
    
    split_config = SplitConfig(in_sample_start="2008-01-01", in_sample_end=is_end)
    
    # Backtest config: enforce no-lookahead default (signal on T, fill on T+1 open)
    backtest_config = BacktestConfig(
        initial_capital=float(capital),
        allow_short=not no_short,
        allow_fractional=True,
        execution_price="next_open",
        signal_lag=0,
        position_size=1.0,
    )
    
    # Run search (IS optimize only; OOS validation only)
    all_frames = []
    for strategy_class in strategies_to_test:
        click.echo(f"\n{'='*40}")
        click.echo(f"Searching: {strategy_class.__name__}")
        click.echo('='*40)

        df_res = run_search(
            data=data_df,
            strategy_class=strategy_class,
            cost_model=cost_model_obj,
            backtest_config=backtest_config,
            split_config=split_config,
            search_mode=str(search_mode).lower(),
            n_samples=int(n_samples),
            seed=int(seed),
            max_grid_combinations=int(max_combinations),
            include_sizer_in_grid=bool(grid_include_sizer),
        )
        df_res["strategy_name"] = strategy_class.__name__
        all_frames.append(df_res)
    
    click.echo(f"\n{'='*60}")
    click.echo("WRITING OUTPUTS")
    click.echo('='*60)

    df_all = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    report_gen = ReportGenerator()

    # results_all.csv
    all_path = report_gen.save_results_csv(df_all.to_dict(orient="records"), filename=output_all)
    click.echo(f"  [OK] results_all.csv saved: {all_path}")

    # results_top.csv (by IS score)
    if len(df_all) > 0 and "is_score" in df_all.columns:
        df_top = df_all.sort_values("is_score", ascending=False).head(int(top_n))
    else:
        df_top = df_all
    top_path = report_gen.save_results_csv(df_top.to_dict(orient="records"), filename=output_top)
    click.echo(f"  [OK] results_top.csv saved: {top_path}")

    # results_oos_pass.csv
    if len(df_all) > 0 and "oos_pass" in df_all.columns:
        df_pass = df_all[df_all["oos_pass"] == True].copy()
    else:
        df_pass = df_all
    pass_path = report_gen.save_results_csv(df_pass.to_dict(orient="records"), filename=output_oos_pass)
    click.echo(f"  [OK] results_oos_pass.csv saved: {pass_path}")

    # research_report.md
    md_path = write_research_report(df_all, out_path=(REPORTS_DIR / output_report))
    click.echo(f"  [OK] research_report.md saved: {md_path}")

    click.echo(f"\n[OK] Research complete! Rows evaluated: {len(df_all)}")


@cli.command()
def strategies():
    """List all available strategies."""
    click.echo("\nAvailable Strategies:")
    click.echo("-" * 40)
    
    for name, cls in STRATEGY_REGISTRY.items():
        instance = cls()
        click.echo(f"\n  {name}")
        click.echo(f"    Class: {cls.__name__}")
        click.echo(f"    Default params: {instance.get_default_params()}")
        
        param_grid = instance.get_param_grid()
        total_combos = 1
        for values in param_grid.values():
            total_combos *= len(values)
        click.echo(f"    Grid search combinations: {total_combos}")


@cli.command()
@click.option('--clear-cache', is_flag=True, help='Clear all cached data')
@click.option('--clear-results', is_flag=True, help='Clear all results')
def clean(clear_cache, clear_results):
    """Clean cached data and results."""
    if clear_cache:
        fetcher = DataFetcher()
        fetcher.clear_cache()
        click.echo("[OK] Cache cleared")
    
    if clear_results:
        import shutil
        if RESULTS_DIR.exists():
            for f in RESULTS_DIR.glob('*'):
                if f.is_file():
                    f.unlink()
            click.echo("[OK] Results cleared")
        
        if REPORTS_DIR.exists():
            for f in REPORTS_DIR.glob('*'):
                if f.is_file():
                    f.unlink()
            click.echo("[OK] Reports cleared")


def main():
    """Main entry point."""
    cli()


if __name__ == '__main__':
    main()


