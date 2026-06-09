"""市场扫描选股器"""
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from stock_analysis.data.fetcher import StockDataFetcher
from stock_analysis.technical.indicators import calc_rsi, calc_macd, calc_ma


class MarketScanner:
    def __init__(self, fetcher: Optional[StockDataFetcher] = None):
        self.fetcher = fetcher or StockDataFetcher()

    def scan_volume_surge(self, universe: List[str], threshold: float = 1.5) -> List[Dict]:
        """扫描放量突破"""
        results = []
        for symbol in universe:
            try:
                df = self.fetcher.fetch_history(symbol, period="1mo")
                if df.empty or "volume" not in df.columns:
                    continue

                avg_vol = df["volume"].iloc[:-1].mean()
                latest_vol = df["volume"].iloc[-1]

                if avg_vol > 0 and latest_vol / avg_vol > threshold:
                    price_change = (df["close"].iloc[-1] / df["close"].iloc[-2] - 1) * 100
                    results.append({
                        "symbol": symbol,
                        "volume_ratio": round(latest_vol / avg_vol, 2),
                        "price_change": round(price_change, 2),
                        "score": round(min(1.0, latest_vol / avg_vol / 5), 3),
                    })
            except Exception:
                continue

        return sorted(results, key=lambda x: x["score"], reverse=True)

    def scan_oversold(self, universe: List[str], rsi_threshold: float = 30) -> List[Dict]:
        """扫描超卖机会"""
        results = []
        for symbol in universe:
            try:
                df = self.fetcher.fetch_history(symbol, period="3mo")
                if df.empty:
                    continue

                rsi = calc_rsi(df, period=14)
                if len(rsi) == 0:
                    continue

                latest_rsi = float(rsi.iloc[-1])
                if latest_rsi < rsi_threshold:
                    score = 1 - (latest_rsi / rsi_threshold)
                    results.append({
                        "symbol": symbol,
                        "rsi": round(latest_rsi, 1),
                        "price": round(float(df["close"].iloc[-1]), 2),
                        "score": round(score, 3),
                    })
            except Exception:
                continue

        return sorted(results, key=lambda x: x["score"], reverse=True)

    def scan_golden_cross(self, universe: List[str]) -> List[Dict]:
        """扫描金叉信号（MA5 上穿 MA20）"""
        results = []
        for symbol in universe:
            try:
                df = self.fetcher.fetch_history(symbol, period="3mo")
                if df.empty:
                    continue

                mas = calc_ma(df, periods=[5, 20])
                ma5 = mas.get("ma_5", pd.Series())
                ma20 = mas.get("ma_20", pd.Series())

                if len(ma5) < 2 or len(ma20) < 2:
                    continue

                # 检测金叉: 前一天 MA5 <= MA20, 今天 MA5 > MA20
                if (ma5.iloc[-1] > ma20.iloc[-1] and ma5.iloc[-2] <= ma20.iloc[-2]):
                    spread = float((ma5.iloc[-1] - ma20.iloc[-1]) / ma20.iloc[-1] * 100)
                    results.append({
                        "symbol": symbol,
                        "type": "golden_cross",
                        "ma5": round(float(ma5.iloc[-1]), 2),
                        "ma20": round(float(ma20.iloc[-1]), 2),
                        "score": round(min(1.0, abs(spread) / 2), 3),
                    })
            except Exception:
                continue

        return sorted(results, key=lambda x: x["score"], reverse=True)

    def rank_results(self, results: List[Dict], criteria: str = "score") -> List[Dict]:
        return sorted(results, key=lambda x: x.get(criteria, 0), reverse=True)
