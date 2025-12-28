# Research Report (IS/OOS Strategy Search)

## 共通設定

- **IS**: 2008-01-01 ~ 2018-12-31（僅用 IS 做最佳化）
- **OOS**: 2019-01-01 ~ latest（僅驗證）
- **執行**: signal on bar T、fill on next-open（由 backtest config 控制）

## 策略家族與結果摘要

### TimeSeriesMomentumStrategy

- **核心**：用動能符號 / 均線交叉 / 突破判斷多空
- **常見高 CAGR 時期**：長趨勢 + 大空頭（可做空）
- **關鍵參數**：lookback_mom、ema_fast/ema_slow、breakout_N/exit_M、ATR stop/trail、pyramiding

- **是否出現 IS 年化 ≥ 30%**: False（0 組）

**Top configs（依 IS score）**

| IS score | IS AnnRet | IS Sharpe | IS MaxDD | Trades | OOS AnnRet | OOS Sharpe | OOS MaxDD | OOS pass |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.031 | 10.0% | 0.66 | 19.3% | 140 | 5.3% | 0.40 | 30.3% | False |
| -0.014 | 7.8% | 0.54 | 23.5% | 138 | 6.0% | 0.45 | 23.3% | False |
| -0.026 | 6.7% | 0.54 | 14.5% | 350 | 7.5% | 0.54 | 24.7% | False |
| -0.036 | 5.3% | 0.56 | 15.9% | 1676 | 6.6% | 0.66 | 14.5% | False |
| -0.039 | 6.4% | 0.49 | 20.4% | 60 | 8.1% | 0.54 | 26.7% | False |

- **IS→OOS 年化衰退（中位數）**: 0.3%
- **IS→OOS Sharpe 衰退（中位數）**: 0.00

