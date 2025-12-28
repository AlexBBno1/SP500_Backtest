"""
Cache manager for storing and retrieving market data.

Supports both CSV and Parquet formats with automatic expiry management.
"""

import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd

from ..config import DataConfig, DATA_DIR


class CacheManager:
    """Manages caching of market data to avoid repeated API calls."""
    
    def __init__(self, config: Optional[DataConfig] = None):
        """
        Initialize the cache manager.
        
        Args:
            config: Data configuration. Uses defaults if not provided.
        """
        self.config = config or DataConfig()
        self.cache_dir = Path(self.config.cache_dir)
        self.raw_dir = self.cache_dir / "raw"
        self.processed_dir = self.cache_dir / "processed"
        self.metadata_file = self.cache_dir / "cache_metadata.json"
        
        # Ensure directories exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Load metadata
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load cache metadata from file."""
        if self.metadata_file.exists():
            with open(self.metadata_file, "r") as f:
                return json.load(f)
        return {"entries": {}}
    
    def _save_metadata(self):
        """Save cache metadata to file."""
        with open(self.metadata_file, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)
    
    def _get_cache_key(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        frequency: str
    ) -> str:
        """Generate a unique cache key for the data request."""
        key_string = f"{symbol}_{start_date}_{end_date}_{frequency}"
        return hashlib.md5(key_string.encode()).hexdigest()[:12]
    
    def _get_cache_path(self, cache_key: str, data_type: str = "raw") -> Path:
        """Get the file path for cached data."""
        base_dir = self.raw_dir if data_type == "raw" else self.processed_dir
        ext = ".parquet" if self.config.cache_format == "parquet" else ".csv"
        return base_dir / f"{cache_key}{ext}"
    
    def is_cached(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        frequency: str
    ) -> bool:
        """
        Check if data is cached and not expired.
        
        Args:
            symbol: Stock/ETF symbol
            start_date: Start date string (YYYY-MM-DD)
            end_date: End date string (YYYY-MM-DD)
            frequency: Data frequency (e.g., '1d')
            
        Returns:
            True if valid cache exists, False otherwise
        """
        cache_key = self._get_cache_key(symbol, start_date, end_date, frequency)
        
        if cache_key not in self.metadata["entries"]:
            return False
        
        entry = self.metadata["entries"][cache_key]
        
        # Check if file exists
        cache_path = self._get_cache_path(cache_key)
        if not cache_path.exists():
            return False
        
        # Check expiry
        cached_time = datetime.fromisoformat(entry["cached_at"])
        expiry = timedelta(days=self.config.cache_expiry_days)
        
        if datetime.now() - cached_time > expiry:
            return False
        
        return True
    
    def get(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        frequency: str
    ) -> Optional[pd.DataFrame]:
        """
        Retrieve cached data if available.
        
        Args:
            symbol: Stock/ETF symbol
            start_date: Start date string
            end_date: End date string
            frequency: Data frequency
            
        Returns:
            DataFrame if cache hit, None otherwise
        """
        if not self.config.use_cache:
            return None
        
        cache_key = self._get_cache_key(symbol, start_date, end_date, frequency)
        
        if not self.is_cached(symbol, start_date, end_date, frequency):
            return None
        
        cache_path = self._get_cache_path(cache_key)
        
        try:
            if self.config.cache_format == "parquet":
                df = pd.read_parquet(cache_path)
            else:
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            
            return df
        except Exception as e:
            print(f"Warning: Failed to read cache: {e}")
            return None
    
    def put(
        self,
        data: pd.DataFrame,
        symbol: str,
        start_date: str,
        end_date: str,
        frequency: str,
        source: str = "unknown"
    ) -> bool:
        """
        Store data in cache.
        
        Args:
            data: DataFrame to cache
            symbol: Stock/ETF symbol
            start_date: Start date string
            end_date: End date string
            frequency: Data frequency
            source: Data source identifier
            
        Returns:
            True if successfully cached, False otherwise
        """
        if not self.config.use_cache:
            return False
        
        cache_key = self._get_cache_key(symbol, start_date, end_date, frequency)
        cache_path = self._get_cache_path(cache_key)
        
        try:
            if self.config.cache_format == "parquet":
                data.to_parquet(cache_path)
            else:
                data.to_csv(cache_path)
            
            # Update metadata
            self.metadata["entries"][cache_key] = {
                "symbol": symbol,
                "start_date": start_date,
                "end_date": end_date,
                "frequency": frequency,
                "source": source,
                "rows": len(data),
                "cached_at": datetime.now().isoformat(),
                "file_path": str(cache_path)
            }
            self._save_metadata()
            
            return True
        except Exception as e:
            print(f"Warning: Failed to cache data: {e}")
            return False
    
    def invalidate(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        frequency: Optional[str] = None
    ):
        """
        Invalidate cache entries matching the criteria.
        
        If all parameters are None, invalidates entire cache.
        """
        if all(p is None for p in [symbol, start_date, end_date, frequency]):
            # Clear all
            for key in list(self.metadata["entries"].keys()):
                self._delete_entry(key)
            self.metadata["entries"] = {}
            self._save_metadata()
            return
        
        # Find matching entries
        to_delete = []
        for key, entry in self.metadata["entries"].items():
            match = True
            if symbol and entry["symbol"] != symbol:
                match = False
            if start_date and entry["start_date"] != start_date:
                match = False
            if end_date and entry["end_date"] != end_date:
                match = False
            if frequency and entry["frequency"] != frequency:
                match = False
            
            if match:
                to_delete.append(key)
        
        for key in to_delete:
            self._delete_entry(key)
            del self.metadata["entries"][key]
        
        self._save_metadata()
    
    def _delete_entry(self, cache_key: str):
        """Delete a cache file."""
        cache_path = self._get_cache_path(cache_key)
        if cache_path.exists():
            cache_path.unlink()
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about current cache status."""
        total_size = 0
        entries = []
        
        for key, entry in self.metadata["entries"].items():
            cache_path = Path(entry["file_path"])
            if cache_path.exists():
                size = cache_path.stat().st_size
                total_size += size
                entries.append({
                    **entry,
                    "size_bytes": size,
                    "size_mb": round(size / (1024 * 1024), 2)
                })
        
        return {
            "total_entries": len(entries),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cache_dir": str(self.cache_dir),
            "entries": entries
        }
    
    def cleanup_expired(self) -> int:
        """Remove expired cache entries. Returns number of entries removed."""
        removed = 0
        
        for key, entry in list(self.metadata["entries"].items()):
            cached_time = datetime.fromisoformat(entry["cached_at"])
            expiry = timedelta(days=self.config.cache_expiry_days)
            
            if datetime.now() - cached_time > expiry:
                self._delete_entry(key)
                del self.metadata["entries"][key]
                removed += 1
        
        if removed > 0:
            self._save_metadata()
        
        return removed


