"""
Research module for parameter optimization and grid search.
"""

from .grid_search import GridSearch, SearchResult
from .optimizer import run_search, DEFAULT_SIZER_SPACE, ScoreConfig, OOSPassConfig

__all__ = [
    "GridSearch",
    "SearchResult",
    "run_search",
    "DEFAULT_SIZER_SPACE",
    "ScoreConfig",
    "OOSPassConfig",
]


