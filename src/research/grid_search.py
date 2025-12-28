"""
Grid search module for parameter optimization.

Performs systematic parameter search with in-sample/out-of-sample validation.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Type
from itertools import product
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import os
import multiprocessing as mp

from ..strategies.base import BaseStrategy
from ..backtester.engine import BacktestEngine, BacktestResult
from ..cost.models import CostModel, SimpleCostModel
from ..config import BacktestConfig, SplitConfig, ResearchConfig
from ..evaluation.metrics import MetricsCalculator, compare_periods


# -----------------------------------------------------------------------------
# Multiprocessing helpers (must be module-level to be picklable on Windows)
# -----------------------------------------------------------------------------

_GS_IS_DATA = None
_GS_OOS_DATA = None
_GS_STRATEGY_CLS = None
_GS_COST_MODEL = None
_GS_BT_CONFIG = None
_GS_SPLIT_CFG = None


def _gs_init_worker(is_data, oos_data, strategy_cls, cost_model, bt_config, split_cfg):
    global _GS_IS_DATA, _GS_OOS_DATA, _GS_STRATEGY_CLS, _GS_COST_MODEL, _GS_BT_CONFIG, _GS_SPLIT_CFG
    _GS_IS_DATA = is_data
    _GS_OOS_DATA = oos_data
    _GS_STRATEGY_CLS = strategy_cls
    _GS_COST_MODEL = cost_model
    _GS_BT_CONFIG = bt_config
    _GS_SPLIT_CFG = split_cfg


def _gs_worker(params: Dict[str, Any]) -> Optional["SearchResult"]:
    try:
        strategy = _GS_STRATEGY_CLS(params)

        is_engine = BacktestEngine(
            data=_GS_IS_DATA,
            strategy=strategy,
            cost_model=_GS_COST_MODEL,
            config=_GS_BT_CONFIG,
        )
        is_result = is_engine.run()

        oos_strategy = _GS_STRATEGY_CLS(params)
        oos_engine = BacktestEngine(
            data=_GS_OOS_DATA,
            strategy=oos_strategy,
            cost_model=_GS_COST_MODEL,
            config=_GS_BT_CONFIG,
        )
        oos_result = oos_engine.run()

        comparison = compare_periods(
            is_result.metrics,
            oos_result.metrics,
            threshold=_GS_SPLIT_CFG.overfit_threshold,
        )

        return SearchResult(
            strategy_name=strategy.name,
            params=params,
            in_sample_metrics=is_result.metrics,
            out_of_sample_metrics=oos_result.metrics,
            overfit_warnings=comparison["warnings"],
        )
    except Exception:
        return None


@dataclass
class SearchResult:
    """
    Results from a single parameter combination search.
    
    Contains both in-sample and out-of-sample metrics.
    """
    strategy_name: str
    params: Dict[str, Any]
    in_sample_metrics: Dict[str, Any]
    out_of_sample_metrics: Dict[str, Any]
    overfit_warnings: List[str] = field(default_factory=list)
    
    def to_flat_dict(self) -> Dict[str, Any]:
        """Flatten to single dict for CSV output."""
        result = {
            "strategy_name": self.strategy_name,
            "parameter_set": str(self.params),
        }
        
        # Add individual params
        for key, value in self.params.items():
            result[f"param_{key}"] = value
        
        # Add IS metrics
        for key, value in self.in_sample_metrics.items():
            result[f"is_{key}"] = value
        
        # Add OOS metrics
        for key, value in self.out_of_sample_metrics.items():
            result[f"oos_{key}"] = value
        
        result["overfit_warnings"] = "; ".join(self.overfit_warnings)
        
        return result
    
    def to_is_oos_dicts(self) -> List[Dict[str, Any]]:
        """Return two dicts, one for IS and one for OOS."""
        is_dict = {
            "strategy_name": self.strategy_name,
            "parameter_set": str(self.params),
            "period_type": "in_sample",
            **self.in_sample_metrics
        }
        
        oos_dict = {
            "strategy_name": self.strategy_name,
            "parameter_set": str(self.params),
            "period_type": "out_of_sample",
            **self.out_of_sample_metrics
        }
        
        return [is_dict, oos_dict]


class GridSearch:
    """
    Performs grid search optimization for trading strategies.
    
    Key features:
    - Systematic search over parameter grid
    - Separate in-sample and out-of-sample evaluation
    - Overfitting detection
    - Progress tracking
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        strategy_class: Type[BaseStrategy],
        cost_model: Optional[CostModel] = None,
        backtest_config: Optional[BacktestConfig] = None,
        split_config: Optional[SplitConfig] = None,
        research_config: Optional[ResearchConfig] = None
    ):
        """
        Initialize grid search.
        
        Args:
            data: Full historical data
            strategy_class: Strategy class to optimize
            cost_model: Transaction cost model
            backtest_config: Backtest configuration
            split_config: Data split configuration
            research_config: Research settings
        """
        self.data = data
        self.strategy_class = strategy_class
        self.cost_model = cost_model or SimpleCostModel()
        self.backtest_config = backtest_config or BacktestConfig()
        self.split_config = split_config or SplitConfig()
        self.research_config = research_config or ResearchConfig()
        
        # Split data
        self.in_sample_data = self._get_in_sample_data()
        self.out_of_sample_data = self._get_out_of_sample_data()
        
        # Results storage
        self.results: List[SearchResult] = []
    
    def _get_in_sample_data(self) -> pd.DataFrame:
        """Get in-sample data slice."""
        start, end = self.split_config.get_in_sample_dates()
        mask = (self.data.index >= start) & (self.data.index <= end)
        return self.data[mask].copy()
    
    def _get_out_of_sample_data(self) -> pd.DataFrame:
        """Get out-of-sample data slice."""
        oos_start = self.split_config.get_out_of_sample_start()
        mask = self.data.index >= oos_start
        return self.data[mask].copy()
    
    def run(
        self,
        param_grid: Optional[Dict[str, List]] = None,
        show_progress: bool = True
    ) -> List[SearchResult]:
        """
        Run grid search over all parameter combinations.
        
        Args:
            param_grid: Parameter grid to search. If None, uses strategy default.
            show_progress: Whether to show progress bar
            
        Returns:
            List of SearchResult for each parameter combination
        """
        # Get parameter grid
        if param_grid is None:
            strategy_instance = self.strategy_class()
            param_grid = strategy_instance.get_param_grid()
        
        # Generate all combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        combinations = list(product(*param_values))
        
        # Limit combinations if needed
        if len(combinations) > self.research_config.max_combinations:
            print(f"Warning: {len(combinations)} combinations exceeds max "
                  f"({self.research_config.max_combinations}). Truncating.")
            combinations = combinations[:self.research_config.max_combinations]
        
        print(f"Running grid search: {len(combinations)} parameter combinations")
        print(f"In-sample: {self.in_sample_data.index[0].date()} to "
              f"{self.in_sample_data.index[-1].date()}")
        print(f"Out-of-sample: {self.out_of_sample_data.index[0].date()} to "
              f"{self.out_of_sample_data.index[-1].date()}")
        
        # Run search
        self.results = []

        # Parallel execution (optional)
        jobs = int(getattr(self.research_config, "parallel_jobs", 1) or 1)
        if jobs == -1:
            jobs = max(1, (os.cpu_count() or 1) - 1)
        jobs = max(1, jobs)

        if jobs > 1:
            # Multiprocessing helper (Windows-safe via spawn)
            ctx = mp.get_context("spawn")

            # Materialize params dicts once (cheap) and run in pool
            param_dicts = [dict(zip(param_names, v)) for v in combinations]

            with ctx.Pool(
                processes=jobs,
                initializer=_gs_init_worker,
                initargs=(
                    self.in_sample_data,
                    self.out_of_sample_data,
                    self.strategy_class,
                    self.cost_model,
                    self.backtest_config,
                    self.split_config,
                ),
            ) as pool:
                it = pool.imap_unordered(_gs_worker, param_dicts, chunksize=10)
                iterator = tqdm(it, total=len(param_dicts)) if show_progress else it
                for out in iterator:
                    if out is not None:
                        self.results.append(out)
        else:
            iterator = tqdm(combinations) if show_progress else combinations
            for param_values in iterator:
                params = dict(zip(param_names, param_values))
                try:
                    result = self._evaluate_params(params)
                    self.results.append(result)
                except Exception as e:
                    if self.research_config.verbose > 0:
                        print(f"Error with params {params}: {e}")
        
        print(f"\nCompleted: {len(self.results)} successful evaluations")
        
        return self.results
    
    def _evaluate_params(self, params: Dict[str, Any]) -> SearchResult:
        """Evaluate a single parameter combination."""
        # Create strategy
        strategy = self.strategy_class(params)
        
        # Run in-sample backtest
        is_engine = BacktestEngine(
            data=self.in_sample_data,
            strategy=strategy,
            cost_model=self.cost_model,
            config=self.backtest_config
        )
        is_result = is_engine.run()
        
        # Run out-of-sample backtest with SAME parameters
        oos_strategy = self.strategy_class(params)
        oos_engine = BacktestEngine(
            data=self.out_of_sample_data,
            strategy=oos_strategy,
            cost_model=self.cost_model,
            config=self.backtest_config
        )
        oos_result = oos_engine.run()
        
        # Compare periods for overfitting
        comparison = compare_periods(
            is_result.metrics,
            oos_result.metrics,
            threshold=self.split_config.overfit_threshold
        )
        
        return SearchResult(
            strategy_name=strategy.name,
            params=params,
            in_sample_metrics=is_result.metrics,
            out_of_sample_metrics=oos_result.metrics,
            overfit_warnings=comparison["warnings"]
        )
    
    def get_results_dataframe(self, format: str = "flat") -> pd.DataFrame:
        """
        Convert results to DataFrame.
        
        Args:
            format: 'flat' for single row per combo, 'long' for IS/OOS rows
            
        Returns:
            DataFrame with all results
        """
        if format == "flat":
            return pd.DataFrame([r.to_flat_dict() for r in self.results])
        else:  # long format
            rows = []
            for r in self.results:
                rows.extend(r.to_is_oos_dicts())
            return pd.DataFrame(rows)
    
    def get_best_params(
        self,
        metric: str = "sharpe_ratio",
        period: str = "out_of_sample"
    ) -> Dict[str, Any]:
        """
        Get best parameters by specified metric.
        
        Args:
            metric: Metric to optimize
            period: 'in_sample' or 'out_of_sample'
            
        Returns:
            Best parameter combination
        """
        if not self.results:
            raise ValueError("No results available. Run search first.")
        
        best_result = None
        best_value = float('-inf')
        
        for result in self.results:
            if period == "in_sample":
                value = result.in_sample_metrics.get(metric, float('-inf'))
            else:
                value = result.out_of_sample_metrics.get(metric, float('-inf'))
            
            if value > best_value:
                best_value = value
                best_result = result
        
        return best_result.params if best_result else {}
    
    def get_top_n(
        self,
        n: int = 10,
        metric: str = "sharpe_ratio",
        period: str = "out_of_sample"
    ) -> List[SearchResult]:
        """
        Get top N results by specified metric.
        
        Args:
            n: Number of results to return
            metric: Metric to sort by
            period: 'in_sample' or 'out_of_sample'
            
        Returns:
            List of top N SearchResults
        """
        if not self.results:
            return []
        
        def get_metric_value(result: SearchResult) -> float:
            if period == "in_sample":
                return result.in_sample_metrics.get(metric, float('-inf'))
            else:
                return result.out_of_sample_metrics.get(metric, float('-inf'))
        
        sorted_results = sorted(self.results, key=get_metric_value, reverse=True)
        return sorted_results[:n]
    
    def print_summary(self, top_n: int = 5):
        """Print summary of search results."""
        if not self.results:
            print("No results available.")
            return
        
        print("\n" + "="*60)
        print("GRID SEARCH RESULTS SUMMARY")
        print("="*60)
        
        print(f"\nTotal combinations evaluated: {len(self.results)}")
        
        # Top by OOS Sharpe
        print(f"\nTop {top_n} by Out-of-Sample Sharpe Ratio:")
        print("-"*60)
        
        top_results = self.get_top_n(top_n, "sharpe_ratio", "out_of_sample")
        
        for i, result in enumerate(top_results, 1):
            is_sharpe = result.in_sample_metrics.get("sharpe_ratio", 0)
            oos_sharpe = result.out_of_sample_metrics.get("sharpe_ratio", 0)
            oos_return = result.out_of_sample_metrics.get("annualized_return", 0)
            oos_dd = result.out_of_sample_metrics.get("max_drawdown", 0)
            
            print(f"\n{i}. {result.strategy_name}")
            print(f"   Params: {result.params}")
            print(f"   IS Sharpe: {is_sharpe:.2f} | OOS Sharpe: {oos_sharpe:.2f}")
            print(f"   OOS Return: {oos_return:.1%} | OOS Max DD: {oos_dd:.1%}")
            
            if result.overfit_warnings:
                print(f"   [!] Warnings: {'; '.join(result.overfit_warnings)}")
        
        # Overfitting summary
        overfit_count = sum(1 for r in self.results if r.overfit_warnings)
        print(f"\n\nOverfitting Warnings: {overfit_count}/{len(self.results)} combinations")


def run_multi_strategy_search(
    data: pd.DataFrame,
    strategies: List[Type[BaseStrategy]],
    cost_model: Optional[CostModel] = None,
    split_config: Optional[SplitConfig] = None,
    show_progress: bool = True
) -> pd.DataFrame:
    """
    Run grid search across multiple strategies.
    
    Args:
        data: Historical data
        strategies: List of strategy classes to test
        cost_model: Cost model to use
        split_config: Data split configuration
        show_progress: Whether to show progress
        
    Returns:
        Combined DataFrame with all results
    """
    all_results = []
    
    for strategy_class in strategies:
        print(f"\n{'='*40}")
        print(f"Searching: {strategy_class.__name__}")
        print('='*40)
        
        searcher = GridSearch(
            data=data,
            strategy_class=strategy_class,
            cost_model=cost_model,
            split_config=split_config
        )
        
        searcher.run(show_progress=show_progress)
        all_results.extend(searcher.results)
    
    # Convert to DataFrame in long format
    rows = []
    for result in all_results:
        rows.extend(result.to_is_oos_dicts())
    
    return pd.DataFrame(rows)


