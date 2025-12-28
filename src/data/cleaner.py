"""
Data cleaner for preprocessing market data.

Handles missing values, validates OHLC relationships, and ensures data consistency.
"""

from typing import Optional, List, Tuple
import pandas as pd
import numpy as np
from datetime import datetime


class DataCleaner:
    """Cleans and validates market data for backtesting."""
    
    def __init__(
        self,
        max_gap_fill: int = 3,
        validate_ohlc: bool = True,
        remove_weekends: bool = True,
        timezone: str = "UTC"
    ):
        """
        Initialize the data cleaner.
        
        Args:
            max_gap_fill: Maximum consecutive missing days to forward fill
            validate_ohlc: Whether to validate OHLC relationships
            remove_weekends: Whether to remove weekend data
            timezone: Target timezone for data
        """
        self.max_gap_fill = max_gap_fill
        self.validate_ohlc = validate_ohlc
        self.remove_weekends = remove_weekends
        self.timezone = timezone
    
    def clean(
        self,
        data: pd.DataFrame,
        symbol: str = "UNKNOWN"
    ) -> Tuple[pd.DataFrame, dict]:
        """
        Clean and validate market data.
        
        Args:
            data: Raw OHLCV DataFrame
            symbol: Symbol name for logging
            
        Returns:
            Tuple of (cleaned DataFrame, cleaning report dict)
        """
        report = {
            "symbol": symbol,
            "original_rows": len(data),
            "issues_found": [],
            "issues_fixed": [],
        }
        
        df = data.copy()
        
        # Step 1: Ensure proper index
        df = self._ensure_datetime_index(df, report)
        
        # Step 2: Remove duplicates
        df = self._remove_duplicates(df, report)
        
        # Step 3: Sort by date
        df = df.sort_index()
        
        # Step 4: Standardize column names
        df = self._standardize_columns(df, report)
        
        # Step 5: Remove weekends if requested
        if self.remove_weekends:
            df = self._remove_weekends(df, report)
        
        # Step 6: Handle missing values
        df = self._handle_missing_values(df, report)
        
        # Step 7: Validate OHLC relationships
        if self.validate_ohlc:
            df = self._validate_ohlc_relationships(df, report)
        
        # Step 8: Ensure numeric types
        df = self._ensure_numeric_types(df, report)
        
        # Step 9: Remove zero/negative prices
        df = self._remove_invalid_prices(df, report)
        
        report["final_rows"] = len(df)
        report["rows_removed"] = report["original_rows"] - report["final_rows"]
        
        return df, report
    
    def _ensure_datetime_index(
        self,
        df: pd.DataFrame,
        report: dict
    ) -> pd.DataFrame:
        """Ensure DataFrame has a proper DatetimeIndex."""
        if not isinstance(df.index, pd.DatetimeIndex):
            # Try to find date column
            date_cols = [c for c in df.columns if 'date' in c.lower()]
            
            if date_cols:
                df['date'] = pd.to_datetime(df[date_cols[0]])
                df = df.set_index('date')
                report["issues_fixed"].append("Converted date column to index")
            else:
                try:
                    df.index = pd.to_datetime(df.index)
                    report["issues_fixed"].append("Converted index to datetime")
                except Exception:
                    report["issues_found"].append("Could not parse date index")
        
        # Localize/convert timezone
        if df.index.tz is None:
            df.index = df.index.tz_localize(self.timezone)
        else:
            df.index = df.index.tz_convert(self.timezone)
        
        return df
    
    def _remove_duplicates(
        self,
        df: pd.DataFrame,
        report: dict
    ) -> pd.DataFrame:
        """Remove duplicate date entries."""
        n_duplicates = df.index.duplicated().sum()
        
        if n_duplicates > 0:
            df = df[~df.index.duplicated(keep='last')]
            report["issues_fixed"].append(f"Removed {n_duplicates} duplicate dates")
        
        return df
    
    def _standardize_columns(
        self,
        df: pd.DataFrame,
        report: dict
    ) -> pd.DataFrame:
        """Standardize column names to lowercase."""
        # Map common variations
        column_map = {
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Adj Close': 'adj_close',
            'Adj. Close': 'adj_close',
            'Volume': 'volume',
            'OPEN': 'open',
            'HIGH': 'high',
            'LOW': 'low',
            'CLOSE': 'close',
            'VOLUME': 'volume',
        }
        
        df.columns = [column_map.get(c, c.lower()) for c in df.columns]
        
        # Check required columns
        required = ['open', 'high', 'low', 'close', 'volume']
        missing = [c for c in required if c not in df.columns]
        
        if missing:
            report["issues_found"].append(f"Missing columns: {missing}")
        
        return df
    
    def _remove_weekends(
        self,
        df: pd.DataFrame,
        report: dict
    ) -> pd.DataFrame:
        """Remove weekend data points."""
        # Monday=0, Sunday=6
        weekend_mask = df.index.dayofweek >= 5
        n_weekend = weekend_mask.sum()
        
        if n_weekend > 0:
            df = df[~weekend_mask]
            report["issues_fixed"].append(f"Removed {n_weekend} weekend rows")
        
        return df
    
    def _handle_missing_values(
        self,
        df: pd.DataFrame,
        report: dict
    ) -> pd.DataFrame:
        """Handle missing values with forward fill (limited)."""
        # Check for missing values
        missing_counts = df.isnull().sum()
        total_missing = missing_counts.sum()
        
        if total_missing > 0:
            report["issues_found"].append(
                f"Found {total_missing} missing values across columns"
            )
            
            # Forward fill with limit
            df = df.ffill(limit=self.max_gap_fill)
            
            # Check remaining missing
            remaining_missing = df.isnull().sum().sum()
            
            if remaining_missing > 0:
                # Drop rows with remaining missing values
                df = df.dropna()
                report["issues_fixed"].append(
                    f"Forward filled {total_missing - remaining_missing} values, "
                    f"dropped {remaining_missing} unfillable rows"
                )
            else:
                report["issues_fixed"].append(
                    f"Forward filled all {total_missing} missing values"
                )
        
        return df
    
    def _validate_ohlc_relationships(
        self,
        df: pd.DataFrame,
        report: dict
    ) -> pd.DataFrame:
        """Validate OHLC relationships (High >= Low, etc.)."""
        issues = []
        
        # High should be >= Low
        invalid_hl = df['high'] < df['low']
        if invalid_hl.any():
            count = invalid_hl.sum()
            issues.append(f"High < Low: {count} rows")
            # Swap high and low
            df.loc[invalid_hl, ['high', 'low']] = df.loc[invalid_hl, ['low', 'high']].values
        
        # High should be >= Open, Close
        invalid_high = (df['high'] < df['open']) | (df['high'] < df['close'])
        if invalid_high.any():
            count = invalid_high.sum()
            issues.append(f"High < Open/Close: {count} rows")
            # Adjust high to max of OHLC
            df.loc[invalid_high, 'high'] = df.loc[invalid_high, ['open', 'high', 'low', 'close']].max(axis=1)
        
        # Low should be <= Open, Close
        invalid_low = (df['low'] > df['open']) | (df['low'] > df['close'])
        if invalid_low.any():
            count = invalid_low.sum()
            issues.append(f"Low > Open/Close: {count} rows")
            # Adjust low to min of OHLC
            df.loc[invalid_low, 'low'] = df.loc[invalid_low, ['open', 'high', 'low', 'close']].min(axis=1)
        
        if issues:
            report["issues_fixed"].extend(issues)
        
        return df
    
    def _ensure_numeric_types(
        self,
        df: pd.DataFrame,
        report: dict
    ) -> pd.DataFrame:
        """Ensure price and volume columns are numeric."""
        numeric_cols = ['open', 'high', 'low', 'close', 'adj_close', 'volume']
        
        for col in numeric_cols:
            if col in df.columns:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    report["issues_fixed"].append(f"Converted {col} to numeric")
        
        return df
    
    def _remove_invalid_prices(
        self,
        df: pd.DataFrame,
        report: dict
    ) -> pd.DataFrame:
        """Remove rows with zero or negative prices."""
        price_cols = ['open', 'high', 'low', 'close']
        
        invalid_mask = pd.Series(False, index=df.index)
        for col in price_cols:
            if col in df.columns:
                invalid_mask |= (df[col] <= 0)
        
        n_invalid = invalid_mask.sum()
        
        if n_invalid > 0:
            df = df[~invalid_mask]
            report["issues_fixed"].append(f"Removed {n_invalid} rows with invalid prices")
        
        return df
    
    def validate_data_quality(
        self,
        df: pd.DataFrame
    ) -> List[str]:
        """
        Validate data quality and return list of warnings.
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            List of warning messages
        """
        warnings = []
        
        # Check date range
        if len(df) > 0:
            date_range = (df.index.max() - df.index.min()).days
            trading_days = len(df)
            expected_trading_days = date_range * 252 / 365  # Approximate
            
            if trading_days < expected_trading_days * 0.9:
                warnings.append(
                    f"Fewer trading days than expected: {trading_days} vs ~{int(expected_trading_days)}"
                )
        
        # Check for large gaps
        if len(df) > 1:
            gaps = df.index.to_series().diff()
            large_gaps = gaps[gaps > pd.Timedelta(days=5)]
            
            if len(large_gaps) > 0:
                warnings.append(f"Found {len(large_gaps)} gaps > 5 days in data")
        
        # Check for extreme returns
        if 'close' in df.columns and len(df) > 1:
            returns = df['close'].pct_change()
            extreme_returns = returns[abs(returns) > 0.2]  # >20% daily return
            
            if len(extreme_returns) > 0:
                warnings.append(f"Found {len(extreme_returns)} days with >20% returns")
        
        # Check volume
        if 'volume' in df.columns:
            zero_volume = (df['volume'] == 0).sum()
            if zero_volume > 0:
                warnings.append(f"Found {zero_volume} days with zero volume")
        
        return warnings


def clean_data(
    data: pd.DataFrame,
    symbol: str = "UNKNOWN",
    **kwargs
) -> Tuple[pd.DataFrame, dict]:
    """
    Convenience function to clean data with default settings.
    
    Args:
        data: Raw OHLCV DataFrame
        symbol: Symbol name for logging
        **kwargs: Additional arguments for DataCleaner
        
    Returns:
        Tuple of (cleaned DataFrame, cleaning report)
    """
    cleaner = DataCleaner(**kwargs)
    return cleaner.clean(data, symbol)


