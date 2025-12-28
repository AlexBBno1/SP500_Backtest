# S&P 500 交易回測研究框架 - 設計文件

> **版本**: 1.0.0 (MVP)  
> **最後更新**: 2024-12-26  
> **狀態**: 設計完成，待實作

---

## 目錄

1. [專案概述](#1-專案概述)
2. [資料來源設計](#2-資料來源設計)
3. [連續合約與 Rollover 設計](#3-連續合約與-rollover-設計)
4. [系統架構](#4-系統架構)
5. [回測引擎與策略介面](#5-回測引擎與策略介面)
6. [成本模型設計](#6-成本模型設計)
7. [Overfitting 防範設計](#7-overfitting-防範設計)
8. [評估指標與輸出規範](#8-評估指標與輸出規範)
9. [已知限制與風險](#9-已知限制與風險)
10. [未來擴充規劃](#10-未來擴充規劃)

---

## 1. 專案概述

### 1.1 目標
建立一個 Python-based 回測研究平台，用於研究 S&P 500 相關商品的交易策略。

### 1.2 設計原則
- **可重跑 (Reproducible)**: 相同參數必定產生相同結果
- **可擴充 (Extensible)**: 新增策略不修改核心引擎
- **研究導向 (Research-oriented)**: 支援系統性參數搜尋與 overfitting 防範

### 1.3 MVP 範圍
- 資料頻率：日線（Daily）
- 時間範圍：2008-01-01 至今
- 主要商品：SPY ETF（免費可取得）
- 策略類型：技術指標類（MA, RSI, MACD, Bollinger Bands）

---

## 2. 資料來源設計

### 2.1 資料來源比較

| 特性 | E-mini S&P 500 (ES) | SPY ETF |
|------|---------------------|---------|
| **資料類型** | 期貨（需處理 rollover） | ETF（連續價格） |
| **免費來源** | 極有限（Yahoo Finance 無完整資料） | Yahoo Finance, Alpha Vantage |
| **付費來源** | CME DataMine, Quandl, IB | 同左 |
| **槓桿** | 約 20x（一口約 $50 × 指數點） | 無槓桿 |
| **交易成本** | 低（約 $2.25/口） | 較高（ETF 買賣價差） |
| **資料複雜度** | 高（需處理連續合約） | 低（直接使用收盤價） |

### 2.2 MVP 資料來源決策

**主要來源: Yahoo Finance (yfinance)**

理由：
1. 免費且穩定
2. SPY 資料完整涵蓋 2008 至今
3. 無需 API key
4. 社群廣泛使用，問題易排除

**資料規格**:
- Symbol: `SPY`
- 頻率: 日線 (1d)
- 欄位: Open, High, Low, Close, Volume, Adj Close
- 使用 Adjusted Close 進行回測（已調整股息與分割）

### 2.3 ES 期貨資料來源（未來擴充）

**免費選項（有限制）**:
1. **Quandl (Nasdaq Data Link)** - 部分免費歷史資料
2. **Investing.com** - 需爬蟲，資料品質不穩定
3. **TradingView** - 可視化用，非 API 取得

**付費選項**:
1. **CME DataMine** - 官方來源，最完整
2. **Quandl Premium** - 連續合約已處理
3. **Interactive Brokers** - 需開戶，歷史資料有限制
4. **Databento** - 新興選項，價格合理

### 2.4 Fallback 機制

```
嘗試順序:
1. ES 期貨連續合約 (若已設定付費來源)
   ↓ 失敗
2. SPY ETF (yfinance)
   ↓ 失敗
3. 使用本地快取
   ↓ 失敗
4. 報錯並終止
```

### 2.5 資料快取設計

```
data/
├── raw/
│   ├── SPY_daily_2008_2024.parquet
│   └── ES_daily_2008_2024.parquet (若有)
├── processed/
│   └── SPY_daily_cleaned.parquet
└── cache_metadata.json
```

**快取策略**:
- 首次下載後存為 Parquet（效率高、型別保留）
- 每日增量更新（只抓取新資料）
- 快取過期時間：1 天（可設定）

### 2.6 資料清洗流程

```python
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. 移除重複日期
    2. 處理缺失值（前向填充，最多 3 天）
    3. 驗證 OHLC 關係（High >= Low, etc.）
    4. 時區統一為 UTC
    5. 確保交易日連續（排除週末、假日）
    """
```

---

## 3. 連續合約與 Rollover 設計

> ⚠️ **MVP 階段使用 SPY，以下設計為未來 ES 期貨擴充準備**

### 3.1 連續合約生成方式

**方法選擇: 成交量切換法 (Volume Switch)**

理由：
- 最能反映市場實際流動性轉移
- 避免到期日強制切換造成的價格跳動
- 業界廣泛採用

### 3.2 Rollover 規則

```
規則: 當次月合約成交量連續 2 天超過當月合約時，進行切換

條件:
- Volume(M+1, day T) > Volume(M, day T) AND
- Volume(M+1, day T-1) > Volume(M, day T-1)

觸發:
- 在 day T+1 開盤時切換至次月合約
```

**ES 合約月份**: 3月、6月、9月、12月（季月）

### 3.3 Back-Adjustment 方法

**方法: 差額調整法 (Difference Adjustment)**

```python
def back_adjust(prices, roll_dates, roll_gaps):
    """
    在每個 rollover 點:
    1. 計算新舊合約收盤價差額: gap = new_close - old_close
    2. 將該日期之前的所有價格減去 gap（累積）
    
    優點: 保留價格變動的絕對值，適合固定停損/停利
    缺點: 早期價格可能為負（極端情況）
    """
```

**替代方案（未實作）**:
- 比例調整法（Ratio Adjustment）：保留報酬率，適合績效計算
- Panama Method：混合方法

### 3.4 Rollover 記錄

每次 rollover 都會記錄到 metadata：

```json
{
  "rollovers": [
    {
      "date": "2024-03-14",
      "from_contract": "ESH24",
      "to_contract": "ESM24",
      "adjustment_gap": -5.25,
      "method": "volume_switch"
    }
  ]
}
```

---

## 4. 系統架構

### 4.1 專案結構

```
sp500_backtest/
├── src/
│   ├── __init__.py
│   ├── run.py                 # CLI 入口
│   ├── config.py              # 全域設定
│   ├── data/
│   │   ├── __init__.py
│   │   ├── fetcher.py         # 資料下載
│   │   ├── cleaner.py         # 資料清洗
│   │   ├── cache.py           # 快取管理
│   │   └── continuous.py      # 連續合約（未來）
│   ├── strategies/
│   │   ├── __init__.py
│   │   ├── base.py            # 策略基類
│   │   ├── ma_crossover.py    # MA 交叉
│   │   ├── rsi.py             # RSI 策略
│   │   ├── macd.py            # MACD 策略
│   │   └── bollinger.py       # Bollinger Bands
│   ├── backtester/
│   │   ├── __init__.py
│   │   ├── engine.py          # 回測引擎
│   │   └── portfolio.py       # 部位管理
│   ├── cost/
│   │   ├── __init__.py
│   │   └── models.py          # 成本模型
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py         # 績效指標
│   │   └── report.py          # 報告生成
│   └── research/
│       ├── __init__.py
│       └── grid_search.py     # 參數掃描
├── data/                      # 資料儲存
├── results/                   # 回測結果
├── reports/                   # 報告輸出
├── tests/                     # 測試
├── requirements.txt
├── pyproject.toml
├── DESIGN.md
└── README.md
```

### 4.2 模組依賴關係

```
                    ┌─────────────┐
                    │   run.py    │ (CLI)
                    └──────┬──────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│    data/      │  │  strategies/  │  │   research/   │
│   fetcher     │  │     base      │  │  grid_search  │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │ backtester/ │
                    │   engine    │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
       ┌──────────┐ ┌──────────┐ ┌──────────────┐
       │  cost/   │ │portfolio │ │  evaluation/ │
       │  models  │ │          │ │   metrics    │
       └──────────┘ └──────────┘ └──────┬───────┘
                                        │
                                        ▼
                                 ┌──────────────┐
                                 │   report     │
                                 └──────────────┘
```

### 4.3 設定檔設計

```python
# config.py

@dataclass
class DataConfig:
    symbol: str = "SPY"
    start_date: str = "2008-01-01"
    end_date: str = "today"  # 動態解析
    frequency: str = "1d"
    cache_dir: str = "data/"
    cache_expiry_days: int = 1

@dataclass  
class BacktestConfig:
    initial_capital: float = 100_000.0
    position_size: float = 1.0  # 全倉
    allow_short: bool = True

@dataclass
class CostConfig:
    commission_per_trade: float = 1.0  # USD
    slippage_pct: float = 0.001  # 0.1%

@dataclass
class SplitConfig:
    in_sample_end: str = "2018-12-31"
    # out_of_sample: 2019-01-01 ~ end_date
```

---

## 5. 回測引擎與策略介面

### 5.1 策略基類 (Abstract Base Class)

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any
import pandas as pd

@dataclass
class Signal:
    """交易訊號"""
    date: pd.Timestamp
    direction: int  # 1: Long, -1: Short, 0: Flat
    strength: float = 1.0  # 訊號強度（未來用於部位調整）

class BaseStrategy(ABC):
    """所有策略必須繼承此基類"""
    
    def __init__(self, params: Dict[str, Any]):
        self.params = params
        self.name = self.__class__.__name__
    
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        生成交易訊號
        
        Args:
            data: OHLCV DataFrame
            
        Returns:
            pd.Series: index=date, values=Signal direction (1, -1, 0)
        """
        pass
    
    @abstractmethod
    def get_param_grid(self) -> Dict[str, list]:
        """回傳參數搜尋空間"""
        pass
    
    def __repr__(self):
        return f"{self.name}({self.params})"
```

### 5.2 回測引擎介面

```python
class BacktestEngine:
    def __init__(
        self,
        data: pd.DataFrame,
        strategy: BaseStrategy,
        cost_model: CostModel,
        config: BacktestConfig
    ):
        pass
    
    def run(self) -> BacktestResult:
        """執行回測，回傳結果物件"""
        pass
```

### 5.3 回測流程

```
1. 載入資料 (data/fetcher)
       │
       ▼
2. 生成訊號 (strategy.generate_signals)
       │
       ▼
3. 逐日模擬
   ├── 檢查訊號變化
   ├── 計算交易成本 (cost_model)
   ├── 更新部位 (portfolio)
   └── 記錄權益曲線
       │
       ▼
4. 計算績效指標 (evaluation/metrics)
       │
       ▼
5. 輸出結果 (BacktestResult)
```

### 5.4 訊號處理規則

```python
"""
訊號定義:
- 1: 做多 (Long)
- 0: 平倉 (Flat)
- -1: 做空 (Short)

訊號變化處理:
- 0 → 1: 買入開倉
- 0 → -1: 賣出開倉
- 1 → 0: 賣出平倉
- -1 → 0: 買入平倉
- 1 → -1: 賣出平倉 + 賣出開倉（2筆交易）
- -1 → 1: 買入平倉 + 買入開倉（2筆交易）
"""
```

---

## 6. 成本模型設計

### 6.1 成本模型介面

```python
from abc import ABC, abstractmethod

class CostModel(ABC):
    @abstractmethod
    def calculate_cost(
        self,
        price: float,
        quantity: float,
        direction: str  # 'buy' or 'sell'
    ) -> float:
        """回傳總交易成本（含手續費+滑價）"""
        pass

class SimpleCostModel(CostModel):
    """簡單成本模型：固定手續費 + 百分比滑價"""
    
    def __init__(
        self,
        commission_per_trade: float = 1.0,
        slippage_pct: float = 0.001
    ):
        self.commission = commission_per_trade
        self.slippage_pct = slippage_pct
    
    def calculate_cost(self, price, quantity, direction):
        slippage = price * abs(quantity) * self.slippage_pct
        return self.commission + slippage
```

### 6.2 成本假設（SPY ETF）

| 成本項目 | 預設值 | 說明 |
|----------|--------|------|
| 手續費 | $1.00/筆 | 假設低成本券商 |
| 滑價 | 0.05% | 日線回測，保守估計 |

### 6.3 成本假設（ES 期貨，未來）

| 成本項目 | 預設值 | 說明 |
|----------|--------|------|
| 手續費 | $2.25/口 | CME + 券商費用 |
| 滑價 | 0.25 tick ($12.50) | 1 tick = $12.50 |

---

## 7. Overfitting 防範設計

### 7.1 資料切分

```
2008-01-01                    2018-12-31  2019-01-01                 Today
     │                              │          │                        │
     ├──────────────────────────────┤          ├────────────────────────┤
     │       IN-SAMPLE (訓練)        │          │   OUT-OF-SAMPLE (測試)  │
     │         約 11 年              │          │        約 6 年          │
     │      用於參數最佳化           │          │   用於最終績效評估       │
     └──────────────────────────────┘          └────────────────────────┘
```

### 7.2 參數搜尋規則

```python
def grid_search(strategy_class, param_grid, data):
    """
    強制規則:
    1. 參數搜尋只能使用 in_sample 資料
    2. 找到最佳參數後，必須在 out_of_sample 上重新評估
    3. 報告必須同時呈現兩個區間的績效
    """
    
    in_sample = data[data.index <= IN_SAMPLE_END]
    out_of_sample = data[data.index > IN_SAMPLE_END]
    
    # 只用 in_sample 搜尋
    best_params = search_on(in_sample, param_grid)
    
    # 用 out_of_sample 驗證
    final_result = evaluate_on(out_of_sample, best_params)
    
    return {
        'best_params': best_params,
        'in_sample_metrics': ...,
        'out_of_sample_metrics': ...
    }
```

### 7.3 Overfitting 警示指標

在報告中自動檢查：

| 警示條件 | 說明 |
|----------|------|
| IS_Sharpe > 2 × OOS_Sharpe | In-sample 過度優化 |
| IS_Return > 2 × OOS_Return | 報酬率落差過大 |
| 參數數量 > 交易次數 / 10 | 參數過多 |
| 最佳參數在邊界 | 可能是局部最優 |

---

## 8. 評估指標與輸出規範

### 8.1 統一輸出欄位

所有策略、所有參數組合必須輸出以下欄位：

```python
@dataclass
class BacktestMetrics:
    # 基本資訊
    strategy_name: str
    parameter_set: Dict[str, Any]
    symbol: str
    period_start: str
    period_end: str
    data_source: str  # 'SPY' or 'ES'
    
    # 績效指標
    total_return: float           # 總報酬率 (%)
    annualized_return: float      # 年化報酬率 (%)
    volatility: float             # 年化波動率 (%)
    sharpe_ratio: float           # Sharpe Ratio (rf=0)
    sortino_ratio: float          # Sortino Ratio
    max_drawdown: float           # 最大回撤 (%)
    max_drawdown_duration: int    # 最大回撤持續天數
    
    # 交易統計
    num_trades: int               # 總交易次數
    win_rate: float               # 勝率 (%)
    avg_win: float                # 平均獲利 (%)
    avg_loss: float               # 平均虧損 (%)
    profit_factor: float          # 獲利因子
    avg_holding_period: float     # 平均持有天數
    
    # 成本資訊
    total_commission: float       # 總手續費
    total_slippage: float         # 總滑價
    cost_drag: float              # 成本拖累 (%)
```

### 8.2 輸出格式

**CSV 輸出** (`results/results.csv`):
```csv
strategy_name,param_short_sma,param_long_sma,period,total_return,sharpe_ratio,...
MACrossover,10,30,in_sample,45.2,1.23,...
MACrossover,10,30,out_of_sample,12.5,0.87,...
MACrossover,20,50,in_sample,38.7,1.15,...
...
```

**Markdown 摘要** (`reports/summary.md`):
```markdown
# 回測結果摘要

## 最佳策略（Out-of-Sample）
| 排名 | 策略 | 參數 | 年化報酬 | Sharpe | 最大回撤 |
|------|------|------|----------|--------|----------|
| 1 | MA Crossover | {10, 30} | 8.5% | 0.92 | -15.2% |
...
```

### 8.3 圖表輸出（可選）

- 權益曲線 (Equity Curve)
- 回撤曲線 (Drawdown)
- 月度報酬熱力圖
- 參數敏感度圖

---

## 9. 已知限制與風險

### 9.1 資料限制

| 限制 | 說明 | 影響 |
|------|------|------|
| 使用 SPY 而非 ES | SPY 無槓桿，報酬特性不同 | 期貨策略績效可能有差異 |
| 僅日線資料 | 無法捕捉日內價格變動 | 高頻策略無法模擬 |
| Yahoo Finance 資料 | 非官方來源，可能有誤差 | 嚴謹研究需交叉驗證 |
| 無法取得即時資料 | 有 15-20 分鐘延遲 | 僅限歷史回測 |

### 9.2 回測假設

| 假設 | 說明 | 現實差異 |
|------|------|----------|
| 成交價 = 收盤價 | 訊號當天收盤執行 | 實際可能在開盤或盤中 |
| 100% 成交 | 不考慮流動性限制 | 大額訂單可能部分成交 |
| 無借券限制 | 放空隨時可行 | 實際可能有借券成本 |
| 固定滑價 | 滑價為固定百分比 | 實際滑價受市場狀況影響 |

### 9.3 模型限制

- **前視偏差 (Look-ahead Bias)**: 已透過逐日模擬避免
- **存活者偏差 (Survivorship Bias)**: SPY 成分股已調整，無法完全避免
- **過擬合風險**: 透過 IS/OOS 切分降低，但無法完全消除

### 9.4 技術風險

| 風險 | 緩解措施 |
|------|----------|
| yfinance API 變更 | 版本鎖定、fallback 機制 |
| 資料下載失敗 | 本地快取、重試機制 |
| 記憶體不足 | 分批處理、使用 Parquet |

---

## 10. 未來擴充規劃

### 10.1 短期 (Phase 2)

- [ ] 支援分鐘線資料
- [ ] 整合 ES 期貨（付費來源）
- [ ] 實作連續合約生成
- [ ] 加入更多策略類型

### 10.2 中期 (Phase 3)

- [ ] Walk-forward 最佳化
- [ ] Monte Carlo 模擬
- [ ] 多商品組合回測
- [ ] 機器學習策略整合

### 10.3 長期 (Phase 4)

- [ ] 即時訊號生成
- [ ] 連接券商 API（Paper Trading）
- [ ] Web UI Dashboard
- [ ] 策略績效資料庫

---

## 附錄 A: 指標計算公式

### Sharpe Ratio
```
Sharpe = (Mean Return - Risk Free Rate) / Std(Return)
       = Mean(Daily Return) / Std(Daily Return) * sqrt(252)
```
*假設 Risk Free Rate = 0*

### Sortino Ratio
```
Sortino = Mean Return / Downside Deviation
Downside Dev = sqrt(mean(min(return, 0)^2))
```

### Maximum Drawdown
```
Drawdown(t) = (Peak(t) - Equity(t)) / Peak(t)
Max Drawdown = max(Drawdown(t)) for all t
```

### Profit Factor
```
Profit Factor = Sum(Winning Trades) / |Sum(Losing Trades)|
```

---

## 附錄 B: 變更歷史

| 版本 | 日期 | 變更內容 |
|------|------|----------|
| 1.0.0 | 2024-12-26 | 初版設計文件 |

---

*此文件由 S&P 500 回測框架團隊維護*


