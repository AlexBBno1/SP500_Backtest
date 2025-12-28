# S&P 500 Trading Strategy Backtest Research Framework

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

一個 Python-based 的回測研究平台，用於研究 S&P 500 相關商品的交易策略。

## 🎯 特點

- **可重跑 (Reproducible)**: 相同參數必定產生相同結果
- **可擴充 (Extensible)**: Plugin 架構，新增策略無需修改核心引擎
- **研究導向 (Research-oriented)**: 支援系統性參數搜尋與 overfitting 防範
- **成本模型**: 內建手續費與滑價模擬
- **In-Sample/Out-of-Sample**: 強制資料切分，防止過擬合

## 📊 支援的策略

| 策略 | 類型 | 說明 |
|------|------|------|
| MA Crossover | 趨勢跟隨 | 短期/長期均線交叉 |
| Triple MA | 趨勢跟隨 | 三重均線確認 |
| RSI | 均值回歸 | 超買超賣反轉 |
| RSI Momentum | 動能 | RSI 突破中線 |
| MACD | 趨勢跟隨 | MACD 與訊號線交叉 |
| MACD Histogram | 動能 | 柱狀圖方向 |
| Bollinger Bands | 均值回歸 | 觸及帶狀邊界反轉 |
| Bollinger Breakout | 突破 | 突破帶狀邊界順勢 |
| **Donchian ATR** ⭐ | 趨勢突破 | EMA 趨勢濾網 + Donchian 突破 + 多重出場 |

### 🆕 TrendFilteredDonchianATR 策略

結合經典的海龜交易法則與現代風險管理：

- **趨勢濾網**: EMA200 確認上升趨勢
- **Donchian 突破**: 價格突破 N 天高點進場
- **多重出場**: Donchian 低軌 + ATR 停損 + Chandelier 移動停損
- **波動率部位調整**: 高波動縮小部位，低波動放大部位

```bash
# 執行 Donchian ATR 回測
python -m src.run backtest --strategy donchian_atr

# 執行 Grid Search
python run_donchian_test.py
```

詳細說明見 [reports/STRATEGY_TrendFilteredDonchianATR.md](reports/STRATEGY_TrendFilteredDonchianATR.md)

## 🚀 快速開始

### 安裝

```bash
# 建立虛擬環境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安裝依賴
pip install -r requirements.txt
```

### 基本使用

```bash
# 查看可用策略
python -m src.run strategies

# 下載資料
python -m src.run data --symbol SPY --start 2008-01-01

# 執行單一回測
python -m src.run backtest --strategy ma_crossover --params '{"short_window": 10, "long_window": 30}'

# 執行參數研究（Grid Search）
python -m src.run research --all-strategies
```

### Python API

```python
from src.data.fetcher import DataFetcher
from src.strategies import MACrossoverStrategy
from src.backtester.engine import run_backtest

# 取得資料
fetcher = DataFetcher()
data, metadata = fetcher.fetch(symbol="SPY", start_date="2008-01-01")

# 建立策略
strategy = MACrossoverStrategy({
    "short_window": 10,
    "long_window": 30,
    "ma_type": "sma"
})

# 執行回測
result = run_backtest(
    data=data,
    strategy=strategy,
    initial_capital=100000,
    commission=1.0,
    slippage_pct=0.0005
)

# 查看結果
print(f"Total Return: {result.metrics['total_return']:.2%}")
print(f"Sharpe Ratio: {result.metrics['sharpe_ratio']:.2f}")
print(f"Max Drawdown: {result.metrics['max_drawdown']:.2%}")
```

## 📁 專案結構

```
sp500_backtest/
├── src/
│   ├── __init__.py
│   ├── run.py                      # CLI 入口
│   ├── config.py                   # 設定管理
│   ├── data/
│   │   ├── fetcher.py              # 資料下載
│   │   ├── cleaner.py              # 資料清洗
│   │   └── cache.py                # 快取管理
│   ├── strategies/
│   │   ├── base.py                 # 策略基類
│   │   ├── ma_crossover.py         # MA 交叉策略
│   │   ├── rsi.py                  # RSI 策略
│   │   ├── macd.py                 # MACD 策略
│   │   ├── bollinger.py            # Bollinger Bands 策略
│   │   └── trend_filtered_donchian_atr.py  # ⭐ Donchian ATR 策略
│   ├── backtester/
│   │   ├── engine.py               # 回測引擎
│   │   └── portfolio.py            # 部位管理
│   ├── cost/
│   │   └── models.py               # 成本模型
│   ├── evaluation/
│   │   ├── metrics.py              # 績效指標
│   │   └── report.py               # 報告生成
│   └── research/
│       └── grid_search.py          # 參數搜尋
├── data/                           # 資料快取
├── results/                        # 回測結果 (CSV)
├── reports/                        # 報告輸出 (MD/HTML)
├── tests/                          # 測試
├── examples/
│   └── quick_start.py              # 範例程式
├── run_donchian_test.py            # ⭐ Donchian ATR 完整驗證腳本
├── requirements.txt
├── pyproject.toml
├── DESIGN.md                       # 設計文件
└── README.md
```

## ⚙️ 設定

### 環境變數

```bash
# 可選：覆蓋預設設定
export BACKTEST_SYMBOL=SPY
export BACKTEST_START_DATE=2008-01-01
export BACKTEST_INITIAL_CAPITAL=100000
```

### In-Sample / Out-of-Sample 切分

預設設定：
- **In-Sample (訓練)**: 2008-01-01 ~ 2018-12-31
- **Out-of-Sample (測試)**: 2019-01-01 ~ 今天

```python
from src.config import SplitConfig

split = SplitConfig(
    in_sample_start="2008-01-01",
    in_sample_end="2018-12-31"
)
```

## 📈 績效指標

所有策略輸出統一指標：

| 指標 | 說明 |
|------|------|
| Total Return | 總報酬率 |
| Annualized Return | 年化報酬率 |
| CAGR | 複合年增長率 |
| Volatility | 年化波動率 |
| Sharpe Ratio | 夏普比率 (rf=0) |
| Sortino Ratio | 索提諾比率 |
| Calmar Ratio | 卡瑪比率 |
| Max Drawdown | 最大回撤 |
| Win Rate | 勝率 |
| Profit Factor | 獲利因子 |
| Avg Holding Period | 平均持有天數 |

## 💰 成本模型

```python
from src.cost.models import SimpleCostModel, FuturesCostModel

# ETF/股票
etf_cost = SimpleCostModel(
    commission_per_trade=1.0,  # 每筆 $1
    slippage_pct=0.0005        # 0.05% 滑價
)

# 期貨（未來）
futures_cost = FuturesCostModel(
    commission_per_contract=2.25,  # 每口 $2.25
    slippage_ticks=1.0,            # 1 tick 滑價
    tick_size=12.50                # E-mini: $12.50/tick
)
```

## 🔬 參數研究

### Grid Search

```python
from src.research.grid_search import GridSearch
from src.strategies import MACrossoverStrategy

searcher = GridSearch(
    data=data,
    strategy_class=MACrossoverStrategy,
    cost_model=cost_model,
    split_config=split_config
)

# 執行搜尋
results = searcher.run()

# 查看最佳參數（OOS）
best_params = searcher.get_best_params(
    metric="sharpe_ratio",
    period="out_of_sample"
)
print(f"Best params: {best_params}")

# 顯示摘要
searcher.print_summary(top_n=5)
```

### 輸出報告

```bash
# 執行研究後，結果會儲存在：
# - results/results.csv      # 完整結果
# - reports/summary.md       # Markdown 摘要
# - reports/report.html      # HTML 報告
```

## ⚠️ 已知限制

### 資料限制
- MVP 使用 SPY ETF（非 ES 期貨）
- 僅支援日線資料
- 資料來源：Yahoo Finance（非官方）

### 回測假設
- 成交價 = 收盤價
- 100% 成交（無部分成交）
- 無借券限制
- 固定滑價

詳見 [DESIGN.md](DESIGN.md) 完整說明。

## 🧪 測試

```bash
# 執行所有測試
pytest tests/ -v

# 執行特定測試
pytest tests/test_strategies.py -v

# 產生覆蓋率報告
pytest tests/ --cov=src --cov-report=html
```

## 📚 新增策略

1. 在 `src/strategies/` 建立新檔案
2. 繼承 `BaseStrategy` 類別
3. 實作 `generate_signals()` 和 `get_param_grid()`
4. 在 `src/strategies/__init__.py` 註冊

```python
# src/strategies/my_strategy.py
from .base import BaseStrategy

class MyStrategy(BaseStrategy):
    def get_default_params(self):
        return {"param1": 10}
    
    def get_param_grid(self):
        return {"param1": [5, 10, 15, 20]}
    
    def generate_signals(self, data):
        # 實作訊號邏輯
        signals = pd.Series(0, index=data.index)
        # ...
        return signals
```

## 📄 License

MIT License - 詳見 [LICENSE](LICENSE)

## 🙏 致謝

- [yfinance](https://github.com/ranaroussi/yfinance) - Yahoo Finance 資料
- [pandas](https://pandas.pydata.org/) - 資料處理
- [numpy](https://numpy.org/) - 數值計算

---

**⚠️ 免責聲明**: 本框架僅供研究與教育用途。過去績效不代表未來表現。實際交易請自行承擔風險。


