"""
Research Optimizer
==================

Provides:
- Random search (preferred for large parameter spaces)
- Grid search (for small spaces)
- Fixed IS/OOS evaluation:
  - IS: 2008-01-01 ~ 2018-12-31
  - OOS: 2019-01-01 ~ latest
- Scoring uses IS only; OOS is validation only.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, List, Optional, Tuple, Type, Literal

import numpy as np
import pandas as pd

from ..backtester.engine import BacktestEngine
from ..config import BacktestConfig, SplitConfig
from ..cost.models import CostModel
from ..strategies.base import BaseStrategy
from ..strategies.wrapper import SizedStrategy
from ..sizing.position_sizer import PositionSizerConfig


SearchMode = Literal["random", "grid"]


DEFAULT_SIZER_SPACE: Dict[str, List[Any]] = {
    "mode": ["fixed_leverage", "volatility_targeting"],
    "fixed_leverage": [1.0, 1.5, 2.0, 3.0],
    "target_vol_annual": [0.10, 0.15, 0.20, 0.25, 0.30],
    "vol_est_window": [20, 60],
    "leverage_cap": [1.0, 2.0, 3.0, 4.0],
    "leverage_floor": [0.0, 0.5, 1.0],
    "max_drawdown_stop": [None, 0.20, 0.30, 0.40],
    "rebalance_freq": ["daily", "weekly"],
}


@dataclass
class ScoreConfig:
    # Primary objective
    primary_metric: str = "annualized_return"

    # Penalties (IS only)
    dd_penalty_start: float = 0.35
    dd_penalty_weight: float = 1.0

    min_trades: int = 20
    trades_penalty_weight: float = 0.10  # per missing trade, scaled later

    min_sharpe: float = 1.0
    sharpe_penalty_weight: float = 0.20


@dataclass
class OOSPassConfig:
    min_ann_return: float = 0.10
    min_sharpe: float = 0.80
    max_drawdown: float = 0.40
    min_trades: int = 20


def score_is(metrics: Dict[str, Any], cfg: Optional[ScoreConfig] = None) -> float:
    cfg = cfg or ScoreConfig()
    ann = float(metrics.get(cfg.primary_metric, 0.0))
    dd = float(metrics.get("max_drawdown", 0.0))
    trades = int(metrics.get("num_trades", 0))
    sharpe = float(metrics.get("sharpe_ratio", 0.0))

    penalty = 0.0

    if dd > cfg.dd_penalty_start:
        penalty += (dd - cfg.dd_penalty_start) * cfg.dd_penalty_weight

    if trades < cfg.min_trades:
        penalty += ((cfg.min_trades - trades) / max(cfg.min_trades, 1)) * cfg.trades_penalty_weight

    if sharpe < cfg.min_sharpe:
        penalty += (cfg.min_sharpe - sharpe) * cfg.sharpe_penalty_weight

    return float(ann - penalty)


def is_oos_pass(metrics: Dict[str, Any], cfg: Optional[OOSPassConfig] = None) -> bool:
    cfg = cfg or OOSPassConfig()
    return (
        float(metrics.get("annualized_return", -np.inf)) >= cfg.min_ann_return
        and float(metrics.get("sharpe_ratio", -np.inf)) >= cfg.min_sharpe
        and float(metrics.get("max_drawdown", np.inf)) <= cfg.max_drawdown
        and int(metrics.get("num_trades", 0)) >= cfg.min_trades
    )


def _random_sample(space: Dict[str, List[Any]], rng: np.random.Generator) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, choices in space.items():
        if not isinstance(choices, list) or len(choices) == 0:
            raise ValueError(f"Param space for '{k}' must be a non-empty list")
        out[k] = choices[int(rng.integers(0, len(choices)))]
    return out


def _grid_combinations(space: Dict[str, List[Any]], max_combinations: Optional[int] = None) -> List[Dict[str, Any]]:
    keys = list(space.keys())
    values = [space[k] for k in keys]
    combos = []
    for vals in product(*values):
        combos.append(dict(zip(keys, vals)))
        if max_combinations is not None and len(combos) >= int(max_combinations):
            break
    return combos


def _make_sizer_config(params: Dict[str, Any]) -> PositionSizerConfig:
    # tolerate string "None"
    mds = params.get("max_drawdown_stop")
    if mds in ("None", "", "null"):
        mds = None

    return PositionSizerConfig(
        mode=str(params.get("mode", "volatility_targeting")),
        fixed_leverage=float(params.get("fixed_leverage", 1.0)),
        target_vol_annual=float(params.get("target_vol_annual", 0.20)),
        vol_est_window=int(params.get("vol_est_window", 20)),
        leverage_cap=float(params.get("leverage_cap", 3.0)),
        leverage_floor=float(params.get("leverage_floor", 0.0)),
        max_drawdown_stop=(None if mds is None else float(mds)),
        rebalance_freq=str(params.get("rebalance_freq", "daily")),
    )


def _flatten_row(
    strategy_name: str,
    strategy_params: Dict[str, Any],
    sizer_params: Dict[str, Any],
    is_metrics: Dict[str, Any],
    oos_metrics: Dict[str, Any],
    is_score_value: float,
    oos_pass: bool,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "strategy_name": strategy_name,
        "parameter_set": str(strategy_params),
        "sizer_set": str(sizer_params),
        "is_score": float(is_score_value),
        "oos_pass": bool(oos_pass),
        "degradation_ann_return": float(oos_metrics.get("annualized_return", 0.0)) - float(is_metrics.get("annualized_return", 0.0)),
        "degradation_sharpe": float(oos_metrics.get("sharpe_ratio", 0.0)) - float(is_metrics.get("sharpe_ratio", 0.0)),
        "degradation_max_dd": float(oos_metrics.get("max_drawdown", 0.0)) - float(is_metrics.get("max_drawdown", 0.0)),
    }

    # Params
    for k, v in strategy_params.items():
        row[f"param_{k}"] = v
    for k, v in sizer_params.items():
        row[f"sizer_{k}"] = v

    # Metrics
    for k, v in is_metrics.items():
        row[f"is_{k}"] = v
    for k, v in oos_metrics.items():
        row[f"oos_{k}"] = v

    return row


def run_search(
    data: pd.DataFrame,
    strategy_class: Type[BaseStrategy],
    cost_model: CostModel,
    backtest_config: BacktestConfig,
    split_config: Optional[SplitConfig] = None,
    search_mode: SearchMode = "random",
    n_samples: int = 2000,
    seed: int = 42,
    max_grid_combinations: int = 2000,
    sizer_space: Optional[Dict[str, List[Any]]] = None,
    include_sizer_in_grid: bool = False,
    score_config: Optional[ScoreConfig] = None,
    oos_pass_config: Optional[OOSPassConfig] = None,
) -> pd.DataFrame:
    split_config = split_config or SplitConfig()
    sizer_space = sizer_space or DEFAULT_SIZER_SPACE
    score_config = score_config or ScoreConfig()
    oos_pass_config = oos_pass_config or OOSPassConfig()

    # Split data
    is_start, is_end = split_config.get_in_sample_dates()
    is_mask = (data.index >= is_start) & (data.index <= is_end)
    oos_start = split_config.get_out_of_sample_start()
    oos_mask = data.index >= oos_start

    is_data = data[is_mask].copy()
    oos_data = data[oos_mask].copy()

    if len(is_data) < 50 or len(oos_data) < 50:
        raise ValueError("Not enough IS/OOS data after split. Check date range.")

    # Prepare param sources
    strat_grid = strategy_class().get_param_grid()

    if search_mode == "grid":
        if include_sizer_in_grid:
            # Cross product (use max_grid_combinations cap)
            strat_combos = _grid_combinations(strat_grid, max_combinations=None)
            sizer_combos = _grid_combinations(sizer_space, max_combinations=None)
            combos: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for sp in strat_combos:
                for zp in sizer_combos:
                    combos.append((sp, zp))
                    if len(combos) >= int(max_grid_combinations):
                        break
                if len(combos) >= int(max_grid_combinations):
                    break
        else:
            strat_combos = _grid_combinations(strat_grid, max_combinations=int(max_grid_combinations))
            # Use default sizer configuration (vol targeting defaults)
            combos = [(sp, {}) for sp in strat_combos]
    else:
        rng = np.random.default_rng(int(seed))
        combos = []
        for _ in range(int(n_samples)):
            sp = _random_sample(strat_grid, rng)
            zp = _random_sample(sizer_space, rng)
            combos.append((sp, zp))

    rows: List[Dict[str, Any]] = []

    for strat_params, sizer_params in combos:
        try:
            base_is = strategy_class(strat_params)
            base_oos = strategy_class(strat_params)
            sizer_cfg = _make_sizer_config(sizer_params) if sizer_params else PositionSizerConfig()

            strat_wrapped_is = SizedStrategy(base_is, sizer_config=sizer_cfg, allow_short=backtest_config.allow_short)
            strat_wrapped_oos = SizedStrategy(base_oos, sizer_config=sizer_cfg, allow_short=backtest_config.allow_short)

            is_engine = BacktestEngine(is_data, strat_wrapped_is, cost_model=cost_model, config=backtest_config)
            oos_engine = BacktestEngine(oos_data, strat_wrapped_oos, cost_model=cost_model, config=backtest_config)

            is_res = is_engine.run()
            oos_res = oos_engine.run()

            is_score_value = score_is(is_res.metrics, score_config)
            oos_ok = is_oos_pass(oos_res.metrics, oos_pass_config)

            rows.append(
                _flatten_row(
                    strategy_name=strategy_class.__name__,
                    strategy_params=strat_params,
                    sizer_params=(sizer_params or PositionSizerConfig().__dict__),
                    is_metrics=is_res.metrics,
                    oos_metrics=oos_res.metrics,
                    is_score_value=is_score_value,
                    oos_pass=oos_ok,
                )
            )
        except Exception:
            # Skip failed configs (indicator warmup, bad params, etc.)
            continue

    return pd.DataFrame(rows)


