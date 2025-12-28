"""
Configuration module for the backtest framework.

All configuration is centralized here for easy management and modification.
"""

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Optional, Dict, Any
from pathlib import Path
import os


# =============================================================================
# Base Paths
# =============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Ensure directories exist
for dir_path in [DATA_DIR, RESULTS_DIR, REPORTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Data Configuration
# =============================================================================

@dataclass
class DataConfig:
    """Configuration for data fetching and storage."""
    
    # Primary symbol (SPY as fallback for MVP)
    symbol: str = "SPY"
    
    # Date range
    start_date: str = "2008-01-01"
    end_date: str = "today"  # Will be resolved to actual date
    
    # Data frequency
    frequency: str = "1d"  # Daily data for MVP
    
    # Cache settings
    cache_dir: Path = field(default_factory=lambda: DATA_DIR)
    cache_expiry_days: int = 1
    use_cache: bool = True
    cache_format: str = "parquet"  # 'parquet' or 'csv'
    
    # Data source priority
    primary_source: str = "yfinance"
    fallback_enabled: bool = True
    
    def __post_init__(self):
        """Resolve dynamic values."""
        if self.end_date == "today":
            self.end_date = date.today().isoformat()
        
        if isinstance(self.cache_dir, str):
            self.cache_dir = Path(self.cache_dir)


# =============================================================================
# Backtest Configuration
# =============================================================================

@dataclass
class BacktestConfig:
    """Configuration for backtesting engine."""
    
    # Capital settings
    initial_capital: float = 100_000.0
    
    # Position sizing
    position_size: float = 1.0  # 1.0 = 100% of capital
    position_type: str = "percent"  # 'percent' or 'fixed'
    
    # Trading rules
    allow_short: bool = True
    allow_fractional: bool = True  # For ETF shares
    
    # Execution assumptions
    execution_price: str = "close"  # 'open', 'close', 'next_open'
    signal_lag: int = 0  # Days between signal and execution
    
    def validate(self):
        """Validate configuration values."""
        assert self.initial_capital > 0, "Initial capital must be positive"
        assert 0 < self.position_size <= 1, "Position size must be between 0 and 1"
        assert self.execution_price in ["open", "close", "next_open"]


# =============================================================================
# Cost Model Configuration
# =============================================================================

@dataclass
class CostConfig:
    """Configuration for transaction costs."""
    
    # Commission settings
    commission_type: str = "per_trade"  # 'per_trade', 'per_share', 'percent'
    commission_per_trade: float = 1.0  # USD per trade
    commission_per_share: float = 0.005  # USD per share (if per_share)
    commission_percent: float = 0.0  # Percentage of trade value (if percent)
    min_commission: float = 0.0  # Minimum commission per trade
    
    # Slippage settings
    slippage_type: str = "percent"  # 'percent', 'fixed', 'ticks'
    slippage_percent: float = 0.0005  # 0.05% default
    slippage_fixed: float = 0.01  # Fixed USD (if fixed)
    slippage_ticks: float = 1.0  # Number of ticks (if ticks)
    tick_size: float = 0.01  # Price per tick
    
    def get_commission(self, price: float, quantity: float) -> float:
        """Calculate commission based on configuration."""
        if self.commission_type == "per_trade":
            return max(self.commission_per_trade, self.min_commission)
        elif self.commission_type == "per_share":
            return max(abs(quantity) * self.commission_per_share, self.min_commission)
        elif self.commission_type == "percent":
            return max(price * abs(quantity) * self.commission_percent, self.min_commission)
        return 0.0
    
    def get_slippage(self, price: float, quantity: float) -> float:
        """Calculate slippage based on configuration."""
        if self.slippage_type == "percent":
            return price * abs(quantity) * self.slippage_percent
        elif self.slippage_type == "fixed":
            return self.slippage_fixed
        elif self.slippage_type == "ticks":
            return self.slippage_ticks * self.tick_size * abs(quantity)
        return 0.0


# =============================================================================
# In-Sample / Out-of-Sample Split Configuration
# =============================================================================

@dataclass
class SplitConfig:
    """Configuration for data splitting to prevent overfitting."""
    
    # Split dates
    in_sample_start: str = "2008-01-01"
    in_sample_end: str = "2018-12-31"
    # out_of_sample: 2019-01-01 to end_date (implicit)
    
    # Validation
    require_oos_evaluation: bool = True  # Force OOS evaluation
    warn_on_overfit: bool = True  # Warn if IS >> OOS performance
    overfit_threshold: float = 2.0  # IS Sharpe > 2x OOS Sharpe = warning
    
    def get_in_sample_dates(self) -> tuple:
        """Return in-sample date range."""
        return (self.in_sample_start, self.in_sample_end)
    
    def get_out_of_sample_start(self) -> str:
        """Return out-of-sample start date."""
        # Day after in_sample_end
        end = datetime.strptime(self.in_sample_end, "%Y-%m-%d")
        oos_start = end.replace(year=end.year + 1, month=1, day=1)
        return oos_start.strftime("%Y-%m-%d")


# =============================================================================
# Research / Grid Search Configuration
# =============================================================================

@dataclass
class ResearchConfig:
    """Configuration for parameter research and optimization."""
    
    # Grid search settings
    search_method: str = "grid"  # 'grid', 'random' (future)
    max_combinations: int = 1000  # Limit for safety
    parallel_jobs: int = 1  # -1 for all cores (future)
    
    # Output settings
    output_dir: Path = field(default_factory=lambda: RESULTS_DIR)
    save_all_results: bool = True
    top_n_results: int = 10
    
    # Progress
    show_progress: bool = True
    verbose: int = 1  # 0=silent, 1=summary, 2=detailed


# =============================================================================
# Master Configuration
# =============================================================================

@dataclass
class Config:
    """Master configuration containing all sub-configurations."""
    
    data: DataConfig = field(default_factory=DataConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create configuration from dictionary."""
        return cls(
            data=DataConfig(**config_dict.get("data", {})),
            backtest=BacktestConfig(**config_dict.get("backtest", {})),
            cost=CostConfig(**config_dict.get("cost", {})),
            split=SplitConfig(**config_dict.get("split", {})),
            research=ResearchConfig(**config_dict.get("research", {})),
        )
    
    @classmethod
    def load_from_env(cls) -> "Config":
        """Load configuration with environment variable overrides."""
        from dotenv import load_dotenv
        load_dotenv()
        
        config = cls()
        
        # Override from environment
        if os.getenv("BACKTEST_SYMBOL"):
            config.data.symbol = os.getenv("BACKTEST_SYMBOL")
        if os.getenv("BACKTEST_START_DATE"):
            config.data.start_date = os.getenv("BACKTEST_START_DATE")
        if os.getenv("BACKTEST_INITIAL_CAPITAL"):
            config.backtest.initial_capital = float(os.getenv("BACKTEST_INITIAL_CAPITAL"))
        
        return config


# =============================================================================
# Default Configuration Instance
# =============================================================================

DEFAULT_CONFIG = Config()


