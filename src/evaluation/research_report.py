"""
Generate a research markdown report tailored for strategy search runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ..config import REPORTS_DIR


@dataclass
class ResearchReportConfig:
    title: str = "Research Report (IS/OOS Strategy Search)"
    top_n_per_strategy: int = 5
    is_ann_target: float = 0.30


STRATEGY_DOCS: Dict[str, str] = {
    "TimeSeriesMomentumStrategy": (
        "- **核心**：用動能符號 / 均線交叉 / 突破判斷多空\n"
        "- **常見高 CAGR 時期**：長趨勢 + 大空頭（可做空）\n"
        "- **關鍵參數**：lookback_mom、ema_fast/ema_slow、breakout_N/exit_M、ATR stop/trail、pyramiding\n"
    ),
    "VolatilityBreakoutStrategy": (
        "- **核心**：波動收縮（NRx / Bollinger squeeze）後的突破\n"
        "- **常見高 CAGR 時期**：趨勢啟動段（單邊趨勢）\n"
        "- **關鍵參數**：entry_breakout_N、squeeze_window/quantile、ATR stop/trail、cooldown\n"
    ),
    "RegimeSwitchingStrategy": (
        "- **核心**：牛熊 regime 切換（MA 或 realized vol quantile）\n"
        "- **常見高 CAGR 時期**：牛市提高曝險、熊市降風險或做空\n"
        "- **關鍵參數**：regime_ma_len、vol_window/quantile、bear_mode、leverage_bull/bear、rebalance\n"
    ),
    "MeanReversionTrendFilterStrategy": (
        "- **核心**：上升趨勢內做回撤買入（RSI oversold / 觸下軌）\n"
        "- **常見高 CAGR 時期**：長期上升趨勢中的震盪與回撤\n"
        "- **關鍵參數**：trend_filter_ma、rsi_len/rsi_buy、bb_len/bb_k、exit type、ATR stop\n"
    ),
}


def write_research_report(
    results_all: pd.DataFrame,
    out_path: Optional[Path] = None,
    cfg: Optional[ResearchReportConfig] = None,
) -> Path:
    cfg = cfg or ResearchReportConfig()
    out_path = out_path or (REPORTS_DIR / "research_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = results_all.copy()
    lines = []
    lines.append(f"# {cfg.title}\n\n")
    lines.append("## 共通設定\n\n")
    lines.append("- **IS**: 2008-01-01 ~ 2018-12-31（僅用 IS 做最佳化）\n")
    lines.append("- **OOS**: 2019-01-01 ~ latest（僅驗證）\n")
    lines.append("- **執行**: signal on bar T、fill on next-open（由 backtest config 控制）\n\n")

    if len(df) == 0:
        lines.append("（無結果：可能是參數組合全部失敗或資料期間不足）\n")
        out_path.write_text("".join(lines), encoding="utf-8")
        return out_path

    # Per-strategy summary
    lines.append("## 策略家族與結果摘要\n\n")
    for strat in sorted(df["strategy_name"].unique()):
        sub = df[df["strategy_name"] == strat].copy()
        lines.append(f"### {strat}\n\n")
        lines.append(STRATEGY_DOCS.get(strat, "- （此策略尚未提供文字說明）\n"))
        lines.append("\n")

        # IS>30% existence
        has_30 = bool((sub.get("is_annualized_return", 0.0) >= cfg.is_ann_target).any())
        n_30 = int((sub.get("is_annualized_return", 0.0) >= cfg.is_ann_target).sum())
        lines.append(f"- **是否出現 IS 年化 ≥ {cfg.is_ann_target:.0%}**: {has_30}（{n_30} 組）\n")

        # Top by IS score
        top = sub.sort_values("is_score", ascending=False).head(cfg.top_n_per_strategy)
        cols = [
            "is_score",
            "is_annualized_return",
            "is_sharpe_ratio",
            "is_max_drawdown",
            "is_num_trades",
            "oos_annualized_return",
            "oos_sharpe_ratio",
            "oos_max_drawdown",
            "oos_num_trades",
            "degradation_ann_return",
            "degradation_sharpe",
            "parameter_set",
            "sizer_set",
            "oos_pass",
        ]
        cols = [c for c in cols if c in top.columns]
        lines.append("\n**Top configs（依 IS score）**\n\n")
        lines.append("| IS score | IS AnnRet | IS Sharpe | IS MaxDD | Trades | OOS AnnRet | OOS Sharpe | OOS MaxDD | OOS pass |\n")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n")
        for _, r in top.iterrows():
            lines.append(
                f"| {float(r.get('is_score', 0.0)):.3f} "
                f"| {float(r.get('is_annualized_return', 0.0)):.1%} "
                f"| {float(r.get('is_sharpe_ratio', 0.0)):.2f} "
                f"| {float(r.get('is_max_drawdown', 0.0)):.1%} "
                f"| {int(r.get('is_num_trades', 0))} "
                f"| {float(r.get('oos_annualized_return', 0.0)):.1%} "
                f"| {float(r.get('oos_sharpe_ratio', 0.0)):.2f} "
                f"| {float(r.get('oos_max_drawdown', 0.0)):.1%} "
                f"| {bool(r.get('oos_pass', False))} |\n"
            )

        # Brief degradation
        if "degradation_ann_return" in sub.columns:
            lines.append("\n- **IS→OOS 年化衰退（中位數）**: "
                         f"{float(sub['degradation_ann_return'].median()):.1%}\n")
        if "degradation_sharpe" in sub.columns:
            lines.append("- **IS→OOS Sharpe 衰退（中位數）**: "
                         f"{float(sub['degradation_sharpe'].median()):.2f}\n")
        lines.append("\n")

    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


