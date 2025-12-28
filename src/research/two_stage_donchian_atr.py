"""
Two-stage research optimization for TrendFilteredDonchianATRStrategy.

Goal:
- Explore parameter regions that satisfy in-sample constraints, then validate OOS health.

Outputs (written to results/ and reports/):
1) results/results_all.csv
2) results/results_filtered.csv
3) reports/research_summary.md

IMPORTANT:
- Out-of-sample metrics are computed for validation only (NOT used to pick params).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import os

from ..data.fetcher import DataFetcher
from ..strategies.trend_filtered_donchian_atr import TrendFilteredDonchianATRStrategy
from ..research.grid_search import GridSearch, SearchResult
from ..cost.models import SimpleCostModel, ZeroCostModel
from ..config import BacktestConfig, SplitConfig, ResearchConfig, RESULTS_DIR, REPORTS_DIR


# =========================
# Constraints / thresholds
# =========================

IS_START = "2008-01-01"
IS_END = "2018-12-31"

IS_MIN_ANN_RETURN = 0.30
IS_MAX_DD = 0.35
IS_MIN_TRADES = 20
IS_MIN_SHARPE = 1.2

OOS_MIN_ANN_RETURN = 0.10
OOS_MAX_DD = 0.40
OOS_MIN_SHARPE = 0.8


def _is_cost_model_enabled(cost_model: Any) -> bool:
    if cost_model is None:
        return False
    if isinstance(cost_model, ZeroCostModel):
        return False
    # Minimal "fee + slippage enabled" guard:
    # require both commission and slippage to be > 0 for SimpleCostModel.
    if isinstance(cost_model, SimpleCostModel):
        return (cost_model.commission_per_trade > 0) and (cost_model.slippage_pct > 0)
    # For other models: assume enabled unless explicitly zero-ish.
    return True


def _passes_hard_constraints(metrics: Dict[str, Any], require_costs_enabled: bool = True, costs_enabled: bool = True) -> Tuple[bool, List[str]]:
    reasons: List[str] = []

    if require_costs_enabled and not costs_enabled:
        reasons.append("cost_model_disabled")

    max_dd = float(metrics.get("max_drawdown", np.inf))
    if max_dd > IS_MAX_DD:
        reasons.append("max_drawdown")

    n_trades = int(metrics.get("num_trades", 0))
    if n_trades < IS_MIN_TRADES:
        reasons.append("num_trades")

    sharpe = float(metrics.get("sharpe_ratio", -np.inf))
    if sharpe < IS_MIN_SHARPE:
        reasons.append("sharpe_ratio")

    return (len(reasons) == 0), reasons


def _oos_healthy(metrics: Dict[str, Any]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []

    ann = float(metrics.get("annualized_return", -np.inf))
    if ann < OOS_MIN_ANN_RETURN:
        reasons.append("annualized_return")

    dd = float(metrics.get("max_drawdown", np.inf))
    if dd > OOS_MAX_DD:
        reasons.append("max_drawdown")

    sharpe = float(metrics.get("sharpe_ratio", -np.inf))
    if sharpe < OOS_MIN_SHARPE:
        reasons.append("sharpe_ratio")

    return (len(reasons) == 0), reasons


def stage1_grid() -> Dict[str, List[Any]]:
    """
    Stage 1 (exploration) grid exactly as requested.
    """
    return {
        "donchian_entry_window": [20, 50, 100, 150],
        "donchian_exit_window": [10, 20, 50],
        "ema_length": [150, 200, 250],
        "atr_length": [14, 20, 30],
        "k_stop": [2.0, 3.0, 4.0],
        "k_trail": [2.0, 3.0, 4.0, 5.0],
        "cooldown_days": [0, 5, 10],
        "target_vol": [None, 0.005, 0.01, 0.015],  # 0.5%, 1.0%, 1.5% (daily)
    }


def _linspace_int(center: int, pct: float = 0.2, points: int = 5, min_value: int = 2) -> List[int]:
    lo = max(min_value, int(round(center * (1 - pct))))
    hi = max(min_value, int(round(center * (1 + pct))))
    if points <= 2 or lo == hi:
        vals = sorted({lo, center, hi})
        return [v for v in vals if v >= min_value]
    raw = np.linspace(lo, hi, points)
    vals = sorted({int(round(x)) for x in raw} | {center})
    return [v for v in vals if v >= min_value]


def _linspace_float(center: float, delta: float = 0.5, step: float = 0.25, min_value: float = 0.1) -> List[float]:
    lo = max(min_value, center - delta)
    hi = max(min_value, center + delta)
    n = int(round((hi - lo) / step)) + 1
    vals = [round(lo + i * step, 4) for i in range(max(n, 1))]
    vals = sorted({v for v in vals} | {round(center, 4)})
    return [v for v in vals if v >= min_value]


def stage2_neighborhood(seed_params: Dict[str, Any]) -> Dict[str, List[Any]]:
    """
    Stage 2 (exploitation): finer grid around a Stage 1 seed that passed IS constraints.

    Per requirement examples:
    - N ± 20%
    - k_stop / k_trail ± 0.5
    - ATR Length ± 5
    """
    N = int(seed_params["donchian_entry_window"])
    L = int(seed_params["atr_length"])
    k_stop = float(seed_params["k_stop"])
    k_trail = float(seed_params["k_trail"])

    # Keep other parameters fixed to isolate stability around the seed region
    return {
        "donchian_entry_window": _linspace_int(N, pct=0.2, points=5, min_value=5),
        "donchian_exit_window": [int(seed_params["donchian_exit_window"])],
        "ema_length": [int(seed_params["ema_length"])],
        "atr_length": sorted({max(2, L - 5), max(2, L - 2), L, L + 2, L + 5}),
        "k_stop": _linspace_float(k_stop, delta=0.5, step=0.25, min_value=0.25),
        "k_trail": _linspace_float(k_trail, delta=0.5, step=0.25, min_value=0.25),
        "cooldown_days": [int(seed_params["cooldown_days"])],
        "target_vol": [seed_params.get("target_vol")],
    }


def _count_combinations(grid: Dict[str, List[Any]]) -> int:
    n = 1
    for v in grid.values():
        n *= len(v)
    return n


def _results_to_frame(
    results: List[SearchResult],
    stage: str,
    costs_enabled: bool,
    seed_id: Optional[int] = None,
    seed_params_str: Optional[str] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for r in results:
        row = r.to_flat_dict()
        row["stage"] = stage
        row["seed_id"] = seed_id
        row["seed_params"] = seed_params_str

        is_m = r.in_sample_metrics
        oos_m = r.out_of_sample_metrics

        is_ok, is_fail_reasons = _passes_hard_constraints(is_m, require_costs_enabled=True, costs_enabled=costs_enabled)
        is_primary = float(is_m.get("annualized_return", -np.inf)) >= IS_MIN_ANN_RETURN
        passes = bool(is_ok and is_primary)

        oos_ok, oos_fail_reasons = _oos_healthy(oos_m)

        row["costs_enabled"] = costs_enabled
        row["is_pass_hard_constraints"] = is_ok
        row["is_fail_reasons"] = ";".join(is_fail_reasons)
        row["is_pass_primary_30pct"] = is_primary
        row["pass_in_sample"] = passes

        row["oos_healthy"] = oos_ok
        row["oos_fail_reasons"] = ";".join(oos_fail_reasons)

        rows.append(row)

    return pd.DataFrame(rows)


def _write_summary_markdown(
    df_all: pd.DataFrame,
    df_filtered: pd.DataFrame,
    data_start: str,
    data_end: str,
    out_path: str,
) -> None:
    # Stage breakdown
    stage1 = df_all[df_all["stage"] == "stage1"]
    stage2 = df_all[df_all["stage"] == "stage2"]

    pass_stage1 = stage1[stage1["pass_in_sample"] == True]
    pass_stage2 = stage2[stage2["pass_in_sample"] == True]

    # Failure reasons (IS)
    fail_reason_counts = (
        stage1[stage1["pass_in_sample"] == False]["is_fail_reasons"]
        .fillna("")
        .str.split(";")
        .explode()
    )
    fail_reason_counts = fail_reason_counts[fail_reason_counts != ""].value_counts()

    # Degradation stats (only for IS-pass rows; OOS is validation)
    def _degrade_stats(df: pd.DataFrame) -> Dict[str, float]:
        if len(df) == 0:
            return {}
        is_ret = df["is_annualized_return"].astype(float)
        oos_ret = df["oos_annualized_return"].astype(float)
        is_sh = df["is_sharpe_ratio"].astype(float)
        oos_sh = df["oos_sharpe_ratio"].astype(float)
        return {
            "median_return_drop": float((oos_ret - is_ret).median()),
            "median_sharpe_drop": float((oos_sh - is_sh).median()),
            "median_return_ratio": float((oos_ret / is_ret.replace(0, np.nan)).median()),
        }

    deg_stage1 = _degrade_stats(pass_stage1)

    # Stability proxy: for each seed (stage2), compute local pass-rate
    stability = None
    if len(stage2) > 0 and "seed_id" in stage2.columns:
        stability = (
            stage2.groupby("seed_id")
            .agg(
                seed_params=("seed_params", "first"),
                n=("pass_in_sample", "size"),
                pass_rate=("pass_in_sample", "mean"),
                oos_healthy_rate=("oos_healthy", "mean"),
                median_is_return=("is_annualized_return", "median"),
                median_oos_return=("oos_annualized_return", "median"),
            )
            .sort_values(["pass_rate", "oos_healthy_rate", "median_is_return"], ascending=False)
        )

    # Sensitivity (Stage1): simple Spearman corr with IS annualized return
    # Use param_* columns (numeric only)
    corr_lines: List[str] = []
    param_cols = [c for c in stage1.columns if c.startswith("param_")]
    numeric_params: List[str] = []
    for c in param_cols:
        s = stage1[c]
        if s.dtype == object:
            # map None -> NaN; try numeric coercion
            s2 = pd.to_numeric(s, errors="coerce")
        else:
            s2 = pd.to_numeric(s, errors="coerce")
        if s2.notna().sum() > 10:
            numeric_params.append(c)
            stage1[c] = s2

    if numeric_params and "is_annualized_return" in stage1.columns:
        tmp = stage1[numeric_params + ["is_annualized_return"]].copy()
        tmp["is_annualized_return"] = pd.to_numeric(tmp["is_annualized_return"], errors="coerce")
        corr = tmp.corr(method="spearman")["is_annualized_return"].drop("is_annualized_return").dropna()
        corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
        for k, v in corr.head(8).items():
            corr_lines.append(f"- `{k}`: Spearman ρ = {v:.3f}")

    # Compose markdown
    lines: List[str] = []
    lines.append("# TrendFilteredDonchianATR 兩階段研究型參數最佳化摘要\n")
    lines.append("## 研究設定\n")
    lines.append(f"- **In-sample**: {IS_START} ~ {IS_END}\n")
    lines.append(f"- **Out-of-sample**: 2019-01-01 ~ {data_end}\n")
    lines.append(f"- **資料涵蓋**: {data_start} ~ {data_end}\n")
    lines.append(f"- **In-sample 目標**: Annualized Return ≥ {IS_MIN_ANN_RETURN:.0%}\n")
    lines.append("- **Hard Constraints (IS)**:\n")
    lines.append(f"  - Max Drawdown ≤ {IS_MAX_DD:.0%}\n")
    lines.append(f"  - Number of Trades ≥ {IS_MIN_TRADES}\n")
    lines.append(f"  - Sharpe Ratio ≥ {IS_MIN_SHARPE:.1f}\n")
    lines.append("  - 成本模型必須啟用（commission + slippage）\n")
    lines.append("\n## 搜尋結果概覽\n")
    lines.append(f"- **Stage 1** combos: {len(stage1)}；IS 達標且通過硬性約束: {len(pass_stage1)}\n")
    lines.append(f"- **Stage 2** combos: {len(stage2)}；IS 達標且通過硬性約束: {len(pass_stage2)}\n")

    if len(pass_stage1) == 0:
        lines.append("\n## 結論：未找到符合條件的穩定區域\n")
        lines.append("在 Stage 1 的大範圍搜尋下，**沒有任何參數組合**同時滿足：\n")
        lines.append(f"- IS 年化 ≥ {IS_MIN_ANN_RETURN:.0%}\n")
        lines.append("- 且通過所有 Hard Constraints\n\n")
        # Best attempt: show top IS annualized return and which constraints bind most
        if "is_annualized_return" in stage1.columns and len(stage1) > 0:
            top = stage1.sort_values("is_annualized_return", ascending=False).head(5)
            lines.append("### 觀察：最接近門檻的組合（依 IS 年化排序，僅供診斷）\n")
            for _, r in top.iterrows():
                lines.append(
                    f"- IS AnnRet={float(r['is_annualized_return']):.1%}, "
                    f"Sharpe={float(r['is_sharpe_ratio']):.2f}, "
                    f"MaxDD={float(r['is_max_drawdown']):.1%}, "
                    f"Trades={int(r['is_num_trades'])}, "
                    f"fail={r.get('is_fail_reasons','')}\n"
                )
        if len(fail_reason_counts) > 0:
            lines.append("\n### 主要卡關點（Stage 1 未通過 Hard Constraints 的原因統計）\n")
            for k, v in fail_reason_counts.head(10).items():
                lines.append(f"- **{k}**: {int(v)}\n")
        lines.append("\n結論上，**在成本模型啟用且風險/交易頻率/Sharpe 約束下，要達成 30% IS 年化可能需要不同的訊號結構或額外槓桿/倉位規則**。\n")
    else:
        lines.append("\n## 結論：存在符合條件的參數區域（IS 達標）\n")
        lines.append("### In-sample vs Out-of-sample 衰退幅度（僅針對 IS 達標集合；OOS 僅驗證）\n")
        if deg_stage1:
            lines.append(f"- **Median(OOS - IS) Annualized Return**: {deg_stage1['median_return_drop']:.1%}\n")
            lines.append(f"- **Median(OOS - IS) Sharpe**: {deg_stage1['median_sharpe_drop']:.2f}\n")
            lines.append(f"- **Median(OOS/IS) Annualized Return ratio**: {deg_stage1['median_return_ratio']:.2f}\n")

        # Stability
        if stability is not None and len(stability) > 0:
            lines.append("\n### 穩定區域檢查（Stage 2 鄰近區域 pass-rate）\n")
            top_regions = stability.head(10)
            for seed_id, r in top_regions.iterrows():
                lines.append(
                    f"- seed_id={int(seed_id)} pass_rate={float(r['pass_rate']):.1%}, "
                    f"oos_healthy_rate={float(r['oos_healthy_rate']):.1%}, "
                    f"n={int(r['n'])}, seed={r['seed_params']}\n"
                )
            # Heuristic: consider "stable" if pass_rate >= 20%
            stable_count = int((stability["pass_rate"] >= 0.2).sum())
            lines.append(f"\n- **穩定區域（pass_rate ≥ 20%）數量**: {stable_count}\n")
        else:
            lines.append("\n### 穩定區域檢查\nStage 2 未產生可用結果（可能是 Stage 1 達標組合為 0 或 Stage 2 執行失敗）。\n")

        # OOS health quick view for IS-pass set
        oos_ok_rate = float(pass_stage1["oos_healthy"].mean()) if len(pass_stage1) else 0.0
        lines.append("\n### Out-of-sample 健康檢查（僅驗證）\n")
        lines.append(f"- **IS 達標集合的 OOS healthy 比例**: {oos_ok_rate:.1%}\n")

    # Sensitivity
    lines.append("\n## 參數敏感度（Stage 1，簡單統計）\n")
    if corr_lines:
        lines.append("### 與 IS 年化報酬的 Spearman 相關（|ρ| 高者較敏感）\n")
        lines.extend([l + "\n" for l in corr_lines])
    else:
        lines.append("（不足以計算或缺少數值型參數欄位）\n")

    # Write file
    out_file = REPORTS_DIR / out_path
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("".join(lines), encoding="utf-8")


def run_two_stage(symbol: str = "SPY") -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Fetch data (prefer "today", fallback to cached 2023-12-31 if offline)
    fetcher = DataFetcher()
    try:
        data, meta = fetcher.fetch(symbol=symbol, start_date=IS_START, end_date="today")
    except Exception:
        data, meta = fetcher.fetch(symbol=symbol, start_date=IS_START, end_date="2023-12-31")

    data_start = str(pd.Timestamp(data.index.min()).date())
    data_end = str(pd.Timestamp(data.index.max()).date())

    split_config = SplitConfig(in_sample_start=IS_START, in_sample_end=IS_END)

    # Ensure realistic costs (fee + slippage enabled)
    cost_model = SimpleCostModel(commission_per_trade=1.0, slippage_pct=0.0005)
    costs_enabled = _is_cost_model_enabled(cost_model)
    if not costs_enabled:
        raise RuntimeError("Cost model is not enabled (must include fee + slippage).")

    # Ensure next_open execution to match "signal on T, execute on T+1"
    backtest_config = BacktestConfig(
        initial_capital=100_000.0,
        allow_short=False,
        execution_price="next_open",
        signal_lag=0,
        position_size=1.0,
    )

    # =========================
    # Stage 1: Exploration grid
    # =========================
    grid1 = stage1_grid()
    n1 = _count_combinations(grid1)

    jobs = max(1, (os.cpu_count() or 1) - 1)

    searcher1 = GridSearch(
        data=data,
        strategy_class=TrendFilteredDonchianATRStrategy,
        cost_model=cost_model,
        backtest_config=backtest_config,
        split_config=split_config,
        research_config=ResearchConfig(
            max_combinations=max(20000, n1),
            parallel_jobs=jobs,
            show_progress=True,
            verbose=1,
        ),
    )
    results1 = searcher1.run(param_grid=grid1, show_progress=True)
    df1 = _results_to_frame(results1, stage="stage1", costs_enabled=costs_enabled)

    # Identify seeds that pass IS
    seeds = df1[df1["pass_in_sample"] == True].copy()

    # =========================
    # Stage 2: Neighborhood grid
    # =========================
    stage2_frames: List[pd.DataFrame] = []

    # Deduplicate seeds by parameter_set string
    seeds = seeds.drop_duplicates(subset=["parameter_set"])

    for seed_id, (_, seed_row) in enumerate(seeds.iterrows(), start=1):
        seed_params = {k.replace("param_", ""): seed_row[k] for k in seed_row.index if k.startswith("param_")}
        # Normalize types
        seed_params["donchian_entry_window"] = int(seed_params["donchian_entry_window"])
        seed_params["donchian_exit_window"] = int(seed_params["donchian_exit_window"])
        seed_params["ema_length"] = int(seed_params["ema_length"])
        seed_params["atr_length"] = int(seed_params["atr_length"])
        seed_params["k_stop"] = float(seed_params["k_stop"])
        seed_params["k_trail"] = float(seed_params["k_trail"])
        seed_params["cooldown_days"] = int(seed_params["cooldown_days"])

        # target_vol can be NaN from CSV; treat as None
        tv = seed_params.get("target_vol")
        if tv is None or (isinstance(tv, float) and np.isnan(tv)):
            seed_params["target_vol"] = None
        else:
            seed_params["target_vol"] = float(tv)

        grid2 = stage2_neighborhood(seed_params)
        n2 = _count_combinations(grid2)

        searcher2 = GridSearch(
            data=data,
            strategy_class=TrendFilteredDonchianATRStrategy,
            cost_model=cost_model,
            backtest_config=backtest_config,
            split_config=split_config,
            research_config=ResearchConfig(
                max_combinations=max(5000, n2),
                parallel_jobs=jobs,
                show_progress=False,
                verbose=0,
            ),
        )
        results2 = searcher2.run(param_grid=grid2, show_progress=False)
        df2 = _results_to_frame(
            results2,
            stage="stage2",
            costs_enabled=costs_enabled,
            seed_id=seed_id,
            seed_params_str=str(seed_params),
        )
        stage2_frames.append(df2)

    df2_all = pd.concat(stage2_frames, ignore_index=True) if stage2_frames else pd.DataFrame()

    # Combine + write outputs
    df_all = pd.concat([df1, df2_all], ignore_index=True)

    # Filtered = IS AnnReturn >= 30% AND passes hard constraints
    df_filtered = df_all[df_all["pass_in_sample"] == True].copy()

    # Stable column ordering for readability
    front_cols = [
        "stage",
        "strategy_name",
        "parameter_set",
        "seed_id",
        "seed_params",
        "pass_in_sample",
        "is_pass_primary_30pct",
        "is_pass_hard_constraints",
        "oos_healthy",
        "is_fail_reasons",
        "oos_fail_reasons",
    ]
    cols = front_cols + [c for c in df_all.columns if c not in front_cols]
    df_all = df_all[cols]
    df_filtered = df_filtered[cols]

    out_all = RESULTS_DIR / "results_all.csv"
    out_filt = RESULTS_DIR / "results_filtered.csv"
    out_all.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_all, index=False)
    df_filtered.to_csv(out_filt, index=False)

    # Summary markdown
    _write_summary_markdown(
        df_all=df_all,
        df_filtered=df_filtered,
        data_start=data_start,
        data_end=data_end,
        out_path="research_summary.md",
    )

    return df_all, df_filtered


def main():
    run_two_stage(symbol="SPY")
    print(f"[OK] Wrote: {RESULTS_DIR / 'results_all.csv'}")
    print(f"[OK] Wrote: {RESULTS_DIR / 'results_filtered.csv'}")
    print(f"[OK] Wrote: {REPORTS_DIR / 'research_summary.md'}")


if __name__ == "__main__":
    main()


