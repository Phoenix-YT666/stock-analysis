"""
数据获取模块 (Stock Data Fetcher)
使用 yfinance 实际获取真实股票数据。
"""

from typing import List, Dict, Optional, Union
from datetime import datetime, timedelta
import pandas as pd


class StockDataFetcher:
    """股票数据获取器 — 主要使用 Yahoo Finance"""

    def __init__(self, cache_ttl: int = 300):
        """
        Args:
            cache_ttl: 缓存有效期(秒)
        """
        self.cache_ttl = cache_ttl
        self._cache: Dict[str, Dict] = {}

    def fetch_history(self, symbol: str, period: str = "6mo",
                     interval: str = "1d") -> pd.DataFrame:
        """获取股票历史 K 线数据

        Args:
            symbol: 股票代码 (如 AAPL, 000001.SZ, 0700.HK)
            period: 时间范围 (1d/5d/1mo/3mo/6mo/1y/2y/5y/max)
            interval: K线间隔 (1m/5m/15m/30m/1h/1d/1wk/1mo)

        Returns:
            DataFrame 包含: Open, High, Low, Close, Volume
        """
        cache_key = f"history_{symbol}_{period}_{interval}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)

            if df.empty:
                print(f"  ⚠️ {symbol}: 未获取到数据，可能代码有误或市场休市")
                return pd.DataFrame()

            # 标准化列名
            df.columns = [col.lower() for col in df.columns]

            self._set_cache(cache_key, df)
            return df

        except Exception as e:
            print(f"  ❌ 获取 {symbol} 数据失败: {e}")
            return pd.DataFrame()

    def fetch_info(self, symbol: str) -> Dict:
        """获取公司基本信息

        Returns:
            {name, sector, industry, market_cap, pe_ratio, eps, dividend_yield,
             beta, 52_week_high, 52_week_low, description, employees, country, website}
        """
        cache_key = f"info_{symbol}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            info = ticker.info

            result = {
                "name": info.get("longName", info.get("shortName", symbol)),
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE", info.get("forwardPE")),
                "eps": info.get("trailingEps"),
                "dividend_yield": info.get("dividendYield"),
                "beta": info.get("beta"),
                "52_week_high": info.get("fiftyTwoWeekHigh"),
                "52_week_low": info.get("fiftyTwoWeekLow"),
                "description": info.get("longBusinessSummary", ""),
                "employees": info.get("fullTimeEmployees"),
                "country": info.get("country"),
                "website": info.get("website"),
                "currency": info.get("currency", "USD"),
            }

            self._set_cache(cache_key, result)
            return result
        except Exception as e:
            print(f"  ❌ 获取 {symbol} 信息失败: {e}")
            return {"name": symbol}

    def fetch_financials(self, symbol: str) -> Dict:
        """获取财务报表数据"""
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)

            return {
                "income_stmt": self._df_to_dict(ticker.financials),
                "balance_sheet": self._df_to_dict(ticker.balance_sheet),
                "cashflow": self._df_to_dict(ticker.cashflow),
                "quarterly_income": self._df_to_dict(ticker.quarterly_financials),
                "earnings": self._get_earnings(ticker),
            }
        except Exception as e:
            print(f"  ❌ 获取 {symbol} 财报失败: {e}")
            return {}

    def fetch_news(self, symbol: str = "", limit: int = 10) -> List[Dict]:
        """获取相关新闻"""
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol) if symbol else yf.Ticker("^GSPC")
            news = ticker.news[:limit]

            return [{
                "title": n.get("title", ""),
                "publisher": n.get("publisher", ""),
                "link": n.get("link", ""),
                "published": datetime.fromtimestamp(n.get("providerPublishTime", 0)).isoformat(),
                "type": n.get("type", ""),
            } for n in news]
        except Exception:
            return []

    def get_market_universe(self, market: str = "us",
                           sector: str = None) -> List[str]:
        """获取市场的股票池

        Args:
            market: us/cn/hk/jp/eu
            sector: 可选行业筛选

        Returns:
            股票代码列表
        """
        # 各市场主要指数成分股（硬编码作为降级方案）
        universes = {
            "us": [
                # 科技
                "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "NFLX",
                "ADBE", "CRM", "INTC", "AMD", "ORCL", "CSCO", "IBM", "QCOM",
                # 金融
                "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW",
                # 医疗
                "JNJ", "PFE", "UNH", "MRK", "ABBV", "BMY", "LLY", "TMO",
                # 消费
                "WMT", "PG", "KO", "PEP", "COST", "HD", "MCD", "NKE", "SBUX",
                # 工业
                "BA", "CAT", "GE", "HON", "MMM", "UPS", "LMT", "RTX",
                # 能源
                "XOM", "CVX", "COP", "SLB", "EOG",
                # ETF
                "SPY", "QQQ", "IWM", "DIA", "VTI",
            ],
            "cn": [
                "000001.SZ", "000002.SZ", "000858.SZ", "002415.SZ",
                "300750.SZ", "600036.SS", "600519.SS", "601318.SS",
                "600276.SS", "601012.SS", "600900.SS", "600030.SS",
            ],
            "hk": [
                "0700.HK", "9988.HK", "0941.HK", "2318.HK", "0388.HK",
                "0005.HK", "0883.HK", "0011.HK", "2382.HK", "1810.HK",
            ],
        }

        return universes.get(market, universes["us"])

    def search_symbol(self, query: str) -> List[Dict]:
        """搜索股票代码"""
        try:
            import yfinance as yf
            ticker = yf.Ticker(query)
            info = ticker.info
            if info.get("symbol"):
                return [{"symbol": info["symbol"], "name": info.get("longName", ""),
                        "exchange": info.get("exchange", "")}]
        except Exception:
            pass
        return []

    # ===== 缓存 =====

    def _get_cached(self, key: str) -> Optional[any]:
        if key in self._cache:
            data, timestamp = self._cache[key]
            if (datetime.now() - timestamp).total_seconds() < self.cache_ttl:
                return data
        return None

    def _set_cache(self, key: str, data):
        self._cache[key] = (data, datetime.now())

    def _df_to_dict(self, df: pd.DataFrame) -> Dict:
        """DataFrame 转为可 JSON 序列化的 dict"""
        if df is None or df.empty:
            return {}
        result = {}
        for col in df.columns:
            result[str(col)[:10]] = {}
            for idx, val in df[col].items():
                if pd.notna(val):
                    result[str(col)[:10]][str(idx)[:10]] = float(val)
        return result

    def _get_earnings(self, ticker) -> List[Dict]:
        """获取盈利数据"""
        try:
            earnings = ticker.earnings
            if earnings is not None and not earnings.empty:
                return [{"date": str(idx)[:10], "revenue": float(row.get("Revenue", 0)),
                        "earnings": float(row.get("Earnings", 0))}
                        for idx, row in earnings.iterrows()]
        except Exception:
            pass
        return []
