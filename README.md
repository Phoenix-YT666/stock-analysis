# 📈 智能股票分析系统 (Stock Analysis)

> AI驱动的多维度股票分析平台，涵盖技术分析、趋势预测、自动选股和风险管理。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

---

## ✨ 核心功能

### 1. 📊 综合分析
- 实时股价数据（支持美股/A股/港股/日股/欧股）
- 技术面 + 基本面双维度分析
- 自动生成买卖信号
- 风险评估与仓位建议

### 2. 📐 技术指标
| 指标 | 说明 |
|------|------|
| MACD | 指数平滑异同移动平均线 |
| RSI | 相对强弱指数 (超买/超卖) |
| Bollinger | 布林带 (波动率分析) |
| MA | 多周期移动平均线 |
| KDJ | 随机指标 |
| Volume | 成交量分析 |

### 3. 🔮 AI趋势预测
- **LSTM**: 长短期记忆神经网络
- **Transformer**: 自注意力时序模型
- **Prophet**: Facebook 时间序列预测
- **Ensemble**: 多模型集成学习
- 置信区间可视化

### 4. 🔍 智能选股
- 放量突破检测
- 金叉/死叉信号
- 超卖反弹机会
- 强势动量筛选
- 多市场跨板块扫描

### 5. 📝 自动报告
- 每日/每周分析报告
- HTML / PDF / Markdown 多格式
- 一键发送到邮箱

---

## 🚀 快速开始

```bash
pip install -r requirements.txt

# 分析一只股票
python main.py analyze AAPL --ai --chart

# 技术指标
python main.py technical TSLA --indicators macd,rsi,bollinger

# AI预测30天走势
python main.py predict NVDA --days 30 --model ensemble --confidence

# 市场扫描选股
python main.py scan --sector tech --criteria volume_surge --top 20

# 生成报告
python main.py report --watchlist AAPL,TSLA,MSFT,GOOGL,AMZN -o report.html

# 启动监控仪表盘
python main.py dashboard --watchlist AAPL,TSLA,NVDA,BTC-USD
```

---

## ⚠️ 免责声明

**本工具仅供学习和研究目的使用，不构成任何投资建议。**

股票市场存在风险，过往表现不代表未来收益。所有AI预测基于历史数据统计模型，不能保证准确性。在做出任何投资决策前，请咨询专业的财务顾问。

---

## 📂 项目结构
```
stock-analysis/
├── main.py                  # 主入口
├── stock_analysis/
│   ├── __init__.py
│   ├── analyzer.py         # 分析引擎核心
│   ├── data/               # 数据获取模块
│   ├── technical/          # 技术指标计算
│   ├── models/             # AI预测模型
│   ├── scanner/            # 市场扫描器
│   └── reports/            # 报告生成
├── data/                    # 缓存数据
├── reports/                # 输出报告
├── tests/
└── requirements.txt
```

## 🛠️ 技术栈
- **数据源**: Yahoo Finance / Alpha Vantage / Tushare
- **技术分析**: TA-Lib / pandas-ta
- **ML模型**: scikit-learn / Prophet / PyTorch
- **可视化**: Plotly / mplfinance / Matplotlib
- **Web仪表盘**: Dash
- **AI分析**: Claude API (Anthropic SDK)

## 📝 License
MIT © Phoenix-YT666
