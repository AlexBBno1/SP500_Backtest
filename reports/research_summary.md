# TrendFilteredDonchianATR 兩階段研究型參數最佳化摘要
## 研究設定
- **In-sample**: 2008-01-01 ~ 2018-12-31
- **Out-of-sample**: 2019-01-01 ~ 2025-12-24
- **資料涵蓋**: 2008-01-02 ~ 2025-12-24
- **In-sample 目標**: Annualized Return ≥ 30%
- **Hard Constraints (IS)**:
  - Max Drawdown ≤ 35%
  - Number of Trades ≥ 20
  - Sharpe Ratio ≥ 1.2
  - 成本模型必須啟用（commission + slippage）

## 搜尋結果概覽
- **Stage 1** combos: 15552；IS 達標且通過硬性約束: 0
- **Stage 2** combos: 0；IS 達標且通過硬性約束: 0

## 結論：未找到符合條件的穩定區域
在 Stage 1 的大範圍搜尋下，**沒有任何參數組合**同時滿足：
- IS 年化 ≥ 30%
- 且通過所有 Hard Constraints

### 觀察：最接近門檻的組合（依 IS 年化排序，僅供診斷）
- IS AnnRet=8.6%, Sharpe=0.68, MaxDD=16.3%, Trades=42, fail=sharpe_ratio
- IS AnnRet=8.6%, Sharpe=0.68, MaxDD=16.3%, Trades=42, fail=sharpe_ratio
- IS AnnRet=8.4%, Sharpe=0.67, MaxDD=16.3%, Trades=42, fail=sharpe_ratio
- IS AnnRet=8.2%, Sharpe=0.66, MaxDD=18.5%, Trades=42, fail=sharpe_ratio
- IS AnnRet=8.2%, Sharpe=0.66, MaxDD=18.5%, Trades=42, fail=sharpe_ratio

### 主要卡關點（Stage 1 未通過 Hard Constraints 的原因統計）
- **sharpe_ratio**: 15552

結論上，**在成本模型啟用且風險/交易頻率/Sharpe 約束下，要達成 30% IS 年化可能需要不同的訊號結構或額外槓桿/倉位規則**。

## 參數敏感度（Stage 1，簡單統計）
### 與 IS 年化報酬的 Spearman 相關（|ρ| 高者較敏感）
- `param_donchian_entry_window`: Spearman ρ = -0.620
- `param_k_trail`: Spearman ρ = 0.333
- `param_donchian_exit_window`: Spearman ρ = 0.325
- `param_target_vol`: Spearman ρ = 0.139
- `param_atr_length`: Spearman ρ = 0.081
- `param_ema_length`: Spearman ρ = 0.045
- `param_k_stop`: Spearman ρ = 0.028
- `param_cooldown_days`: Spearman ρ = 0.022
