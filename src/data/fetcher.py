"""
Data fetcher for downloading market data from various sources.

Primary source: Yahoo Finance (via yfinance)
Fallback: Local cache
"""

from typing import Optional, Tuple
from datetime import datetime, date
import pandas as pd
import warnings

from ..config import DataConfig, DEFAULT_CONFIG
from .cache import CacheManager
from .cleaner import DataCleaner, clean_data


class DataFetcher:
    """
    Fetches market data from various sources with caching support.
    
    Supports:
    - Yahoo Finance (yfinance) - Primary source for SPY
    - Local cache - Automatic caching to avoid repeated API calls
    - Future: ES futures from premium data sources
    """
    
    # Supported symbols and their data sources
    SUPPORTED_SYMBOLS = {
        "SPY": {"source": "yfinance", "type": "etf", "description": "SPDR S&P 500 ETF"},
        "SPX": {"source": "yfinance", "type": "index", "description": "S&P 500 Index"},
        "ES=F": {"source": "yfinance", "type": "futures", "description": "E-mini S&P 500 Futures (Front Month)"},
    }
    
    def __init__(self, config: Optional[DataConfig] = None):
        """
        Initialize the data fetcher.
        
        Args:
            config: Data configuration. Uses defaults if not provided.
        """
        self.config = config or DataConfig()
        self.cache_manager = CacheManager(self.config)
        self.cleaner = DataCleaner()
        
        # Track data source for reporting
        self.last_source = None
        self.last_fetch_info = {}
    
    def fetch(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        frequency: Optional[str] = None,
        force_refresh: bool = False,
        clean: bool = True
    ) -> Tuple[pd.DataFrame, dict]:
        """
        Fetch market data for the specified symbol and date range.
        
        Args:
            symbol: Stock/ETF symbol (default: from config)
            start_date: Start date 'YYYY-MM-DD' (default: from config)
            end_date: End date 'YYYY-MM-DD' or 'today' (default: from config)
            frequency: Data frequency (default: from config)
            force_refresh: If True, skip cache and fetch fresh data
            clean: If True, clean and validate data
            
        Returns:
            Tuple of (DataFrame with OHLCV data, metadata dict)
        """
        # Use config defaults
        symbol = symbol or self.config.symbol
        start_date = start_date or self.config.start_date
        end_date = end_date or self.config.end_date
        frequency = frequency or self.config.frequency
        
        # Resolve 'today'
        if end_date.lower() == "today":
            end_date = date.today().isoformat()
        
        metadata = {
            "symbol": symbol,
            "start_date": start_date,
            "end_date": end_date,
            "frequency": frequency,
            "data_source": None,
            "from_cache": False,
            "rows": 0,
            "cleaning_report": None,
        }
        
        # Try cache first
        if not force_refresh and self.config.use_cache:
            cached_data = self.cache_manager.get(symbol, start_date, end_date, frequency)
            if cached_data is not None:
                metadata["from_cache"] = True
                metadata["data_source"] = "cache"
                metadata["rows"] = len(cached_data)
                self.last_source = "cache"
                return cached_data, metadata
        
        # Fetch from source
        data = None
        source_used = None
        
        # Try primary source
        try:
            data = self._fetch_from_yfinance(symbol, start_date, end_date, frequency)
            source_used = "yfinance"
        except Exception as e:
            warnings.warn(f"Failed to fetch from yfinance: {e}")
        
        # Fallback to SPY if primary fails and symbol is not SPY
        if data is None and symbol != "SPY" and self.config.fallback_enabled:
            warnings.warn(f"Falling back to SPY data (original symbol: {symbol})")
            try:
                data = self._fetch_from_yfinance("SPY", start_date, end_date, frequency)
                source_used = "yfinance (SPY fallback)"
                symbol = "SPY"  # Update symbol for metadata
            except Exception as e:
                raise RuntimeError(
                    f"Failed to fetch data for {symbol} and fallback SPY: {e}"
                )
        
        if data is None:
            raise RuntimeError(f"Could not fetch data for {symbol}")
        
        # Clean data if requested
        if clean:
            data, cleaning_report = self.cleaner.clean(data, symbol)
            metadata["cleaning_report"] = cleaning_report
        
        # Cache the data
        if self.config.use_cache:
            self.cache_manager.put(
                data, symbol, start_date, end_date, frequency, source_used
            )
        
        metadata["data_source"] = source_used
        metadata["rows"] = len(data)
        self.last_source = source_used
        self.last_fetch_info = metadata
        
        return data, metadata
    
    def _fetch_from_yfinance(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        frequency: str
    ) -> pd.DataFrame:
        """
        Fetch data from Yahoo Finance using yfinance.
        
        Args:
            symbol: Stock/ETF symbol
            start_date: Start date
            end_date: End date
            frequency: Data frequency
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError(
                "yfinance is required. Install with: pip install yfinance"
            )
        
        # Map frequency to yfinance format
        freq_map = {
            "1d": "1d",
            "daily": "1d",
            "1h": "1h",
            "1m": "1m",
        }
        yf_interval = freq_map.get(frequency, frequency)
        
        # Create ticker and fetch data
        ticker = yf.Ticker(symbol)
        
        # For daily data, use history method
        data = ticker.history(
            start=start_date,
            end=end_date,
            interval=yf_interval,
            auto_adjust=False,  # Keep original prices
            actions=True,  # Include dividends/splits
        )
        
        if data.empty:
            raise ValueError(f"No data returned for {symbol}")
        
        # Standardize column names
        data.columns = [c.lower().replace(" ", "_") for c in data.columns]
        
        # Keep only OHLCV columns
        columns_to_keep = ['open', 'high', 'low', 'close', 'adj_close', 'volume']
        available_columns = [c for c in columns_to_keep if c in data.columns]
        data = data[available_columns]
        
        return data
    
    def get_available_symbols(self) -> dict:
        """Return dictionary of supported symbols and their info."""
        return self.SUPPORTED_SYMBOLS.copy()
    
    def validate_symbol(self, symbol: str) -> bool:
        """Check if a symbol is supported."""
        return symbol in self.SUPPORTED_SYMBOLS
    
    def get_cache_info(self) -> dict:
        """Get current cache status."""
        return self.cache_manager.get_cache_info()
    
    def clear_cache(self, symbol: Optional[str] = None):
        """Clear cache for a specific symbol or all data."""
        self.cache_manager.invalidate(symbol=symbol)


def fetch_data(
    symbol: str = "SPY",
    start_date: str = "2008-01-01",
    end_date: str = "today",
    **kwargs
) -> pd.DataFrame:
    """
    Convenience function to fetch data with minimal configuration.
    
    Args:
        symbol: Stock/ETF symbol
        start_date: Start date
        end_date: End date
        **kwargs: Additional arguments for DataFetcher.fetch()
        
    Returns:
        DataFrame with OHLCV data
    """
    config = DataConfig(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date
    )
    fetcher = DataFetcher(config)
    data, _ = fetcher.fetch(**kwargs)
    return data


# =============================================================================
# Future Extension: ES Futures Data
# =============================================================================

class ESFuturesDataFetcher:
    """
    Placeholder for ES Futures data fetching.
    
    This class is designed for future implementation when premium data
    sources are available.
    
    Planned data sources:
    - CME DataMine (official)
    - Quandl/Nasdaq Data Link (processed)
    - Interactive Brokers API
    - Databento
    
    Requirements:
    - API credentials stored in environment variables
    - Continuous contract generation
    - Rollover handling
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize ES Futures data fetcher.
        
        Args:
            api_key: API key for data provider (from env if not provided)
        """
        import os
        self.api_key = api_key or os.getenv("ES_DATA_API_KEY")
        
        if not self.api_key:
            warnings.warn(
                "ES_DATA_API_KEY not set. ES futures data requires a premium data source. "
                "Falling back to SPY data for backtesting."
            )
    
    def fetch_continuous(
        self,
        start_date: str,
        end_date: str,
        rollover_method: str = "volume",
        back_adjust: bool = True
    ) -> pd.DataFrame:
        """
        Fetch continuous ES futures contract.
        
        Args:
            start_date: Start date
            end_date: End date
            rollover_method: 'volume', 'open_interest', or 'calendar'
            back_adjust: Whether to back-adjust prices
            
        Returns:
            DataFrame with continuous contract data
            
        Raises:
            NotImplementedError: Premium data source not configured
        """
        raise NotImplementedError(
            "ES Futures continuous contract requires premium data source. "
            "Please configure ES_DATA_API_KEY or use SPY fallback."
        )
    
    def get_rollover_dates(
        self,
        start_date: str,
        end_date: str,
        method: str = "volume"
    ) -> pd.DataFrame:
        """
        Get rollover dates for the specified period.
        
        Returns:
            DataFrame with rollover information
        """
        raise NotImplementedError("Premium data source required")


