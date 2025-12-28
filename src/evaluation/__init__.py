"""
Evaluation module for calculating performance metrics and generating reports.
"""

from .metrics import MetricsCalculator, BacktestMetrics
from .report import ReportGenerator

__all__ = ["MetricsCalculator", "BacktestMetrics", "ReportGenerator"]


