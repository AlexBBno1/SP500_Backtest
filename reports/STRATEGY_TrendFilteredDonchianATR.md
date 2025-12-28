# TrendFilteredDonchianATR 策略說明

> **版本**: 1.0.0  
> **最後更新**: 2024-12-26  
> **類型**: 趨勢跟隨 / 突破策略  
> **方向**: Long-Only (僅做多)

---

## 策略直覺

TrendFilteredDonchianATR 結合了三種經典的量化交易概念：

1. **趨勢濾網 (Trend Filter)**: 使用 EMA200 作為長期趨勢指標，只在價格高於 EMA（上升趨勢）時進場，避免在熊市逆勢做多。

2. **Donchian 突破 (Channel Breakout)**: 當價格突破過去 N 天的最高點時進場，這是經典的「海龜交易法則」核心邏輯。

3. **多重出場機制**: 結合 Donchian 下軌、ATR 初始停損、Chandelier 移動停損三種出場方式，平衡保護利潤與避免被洗出。

---

## 策略邏輯

### A) 趨勢濾網 (Trend Filter)

```
條件: Close > EMA(ema_length)
作用: 僅在上升趨勢中允許進場
```

- 使用前一根 bar 的 EMA 值進行比較（避免 lookahead）
- 預設 EMA 長度: 200 天

### B) 進場條件 (Entry)

```
Donchian High(N) = rolling_max(High, N)
進場訊號: Close > 前一天的 DonchianHigh(N)
執行: 下一根 bar 開盤
```

- 標準 Donchian 突破：今日收盤突破昨日 N 天高點
- 訊號在 bar T 產生，bar T+1 開盤執行（避免 lookahead）

### C) 出場條件 (Exit)

**三種出場條件，任一觸發即出場：**

| 條件 | 公式 | 說明 |
|------|------|------|
| Donchian 下軌 | Close < DonchianLow(M) | 跌破過去 M 天最低點 |
| ATR 初始停損 | Low <= EntryPrice - k_stop × ATR | 硬停損，進場後固定 |
| Chandelier 移動停損 | Low <= HighestSinceEntry - k_trail × ATR | 隨最高點移動的追蹤停損 |

### D) 交易冷卻期 (Cooldown)

```
出場後 cooldown_days 天內不允許再進場
作用: 避免在震盪行情中反覆被洗
```

### E) 部位調整 (Position Sizing)

```
target_vol = 目標日波動率 (例如 1%)
est_vol = ATR / Close (估計波動率)
position_size = clamp(target_vol / est_vol, min_leverage, max_leverage)
```

- 高波動時縮小部位，低波動時放大部位
- 設為 `None` 則使用固定部位

---

## 參數說明

| 參數 | 預設值 | 說明 | Grid Search 範圍 |
|------|--------|------|------------------|
| donchian_entry_window | 50 | 進場 Donchian 通道長度 | [20, 50, 100] |
| donchian_exit_window | 20 | 出場 Donchian 通道長度 | [10, 20, 50] |
| ema_length | 200 | 趨勢濾網 EMA 長度 | [150, 200, 250] |
| atr_length | 14 | ATR 計算週期 | [14, 20] |
| k_stop | 2.0 | 初始停損 ATR 倍數 | [2.0, 3.0] |
| k_trail | 3.0 | 移動停損 ATR 倍數 | [2.0, 3.0, 4.0] |
| cooldown_days | 5 | 出場後冷卻天數 | [0, 5, 10] |
| target_vol | 0.01 | 目標日波動率 (1%) | [0.005, 0.01, 0.015] |

---

## 成本假設

策略使用專案統一的成本模型，不硬編碼在策略內：

| 成本項目 | 預設值 | 說明 |
|----------|--------|------|
| 手續費 | $1.00 / 筆 | 單向，非來回 |
| 滑價 | 0.05% | 按交易金額計算 |

---

## 執行假設

| 項目 | 設定 | 說明 |
|------|------|------|
| 訊號產生 | Bar T 收盤後 | 使用當天收盤價判斷 |
| 訂單執行 | Bar T+1 開盤 | 下一根 bar 開盤價執行 |
| Lookahead 防範 | 指標 shift(1) | 所有比較使用前一天指標 |

---

## 回測結果摘要

### 單一參數組 (2008-2023)

| 指標 | 值 |
|------|-----|
| 總報酬 | -1.26% |
| 年化報酬 | -0.08% |
| Sharpe Ratio | 0.02 |
| Max Drawdown | 23.80% |
| 交易次數 | 130 |
| 勝率 | 47.7% |

### In-Sample vs Out-of-Sample

| 指標 | IS (2008-2018) | OOS (2019-2023) |
|------|----------------|-----------------|
| 年化報酬 | +1.0% | -1.4% |
| Sharpe Ratio | 0.18 | -0.17 |
| Max Drawdown | 11.5% | 23.8% |
| 交易次數 | 76 | 46 |

### Grid Search 最佳參數 (OOS)

| 排名 | 參數 | OOS Sharpe | OOS Return | OOS MaxDD |
|------|------|------------|------------|-----------|
| 1 | entry=20, k_trail=4.0 | 0.67 | 7.2% | 20.0% |
| 2 | entry=20, exit=20, k_trail=4.0 | 0.67 | 7.2% | 20.0% |
| 3 | entry=20, k_stop=3.0, k_trail=4.0 | 0.62 | 6.6% | 21.9% |

---

## 已知限制

1. **Long-Only**: 目前僅支援做多，無法在熊市獲利
2. **日線資料**: 設計用於日線，分鐘線需調整參數
3. **趨勢依賴**: 在震盪市場表現較差
4. **EMA Warmup**: 需要 200+ 天數據才開始產生訊號

---

## 使用範例

### CLI 單一回測

```bash
python -m src.run backtest --strategy donchian_atr \
  --params '{"donchian_entry_window": 20, "k_trail": 4.0}' \
  --symbol SPY --start 2008-01-01 --end 2023-12-31
```

### Python API

```python
from src.strategies import TrendFilteredDonchianATRStrategy
from src.backtester.engine import run_backtest

strategy = TrendFilteredDonchianATRStrategy({
    "donchian_entry_window": 20,
    "donchian_exit_window": 10,
    "ema_length": 200,
    "k_stop": 2.0,
    "k_trail": 4.0,
    "cooldown_days": 0,
})

result = run_backtest(data, strategy, allow_short=False)
print(f"Sharpe: {result.metrics['sharpe_ratio']:.2f}")
```

### Grid Search

```bash
python -m src.run research --strategy donchian_atr
```

---

## 變更歷史

| 版本 | 日期 | 變更 |
|------|------|------|
| 1.0.0 | 2024-12-26 | 初版實作 |

---

*此策略僅供研究用途，過去績效不代表未來表現。*



