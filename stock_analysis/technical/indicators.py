"""
技术指标计算模块 (Technical Indicators)
使用 pandas + numpy 本地计算真实技术指标。
"""

from typing import Dict, List, Optional, Union
import pandas as pd
import numpy as np


def calc_sma(df: pd.DataFrame, period: int = 20,
            column: str = "close") -> pd.Series:
    """简单移动平均线 (SMA)"""
    if column not in df.columns or df.empty:
        return pd.Series(dtype=float)
    return df[column].rolling(window=period).mean()


def calc_ema(df: pd.DataFrame, period: int = 20,
            column: str = "close") -> pd.Series:
    """指数移动平均线 (EMA)"""
    if column not in df.columns or df.empty:
        return pd.Series(dtype=float)
    return df[column].ewm(span=period, adjust=False).mean()


def calc_ma(df: pd.DataFrame, periods: List[int] = [5, 10, 20, 60],
           column: str = "close") -> Dict[str, pd.Series]:
    """计算多个周期的移动平均线"""
    result = {}
    for p in periods:
        result[f"ma_{p}"] = calc_sma(df, p, column)
        result[f"ema_{p}"] = calc_ema(df, p, column)
    return result


def calc_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26,
             signal: int = 9, column: str = "close") -> Dict[str, pd.Series]:
    """MACD 指标

    Returns:
        {macd_line, signal_line, histogram}
    """
    if column not in df.columns or df.empty:
        return {"macd_line": pd.Series(), "signal_line": pd.Series(),
               "histogram": pd.Series()}

    ema_fast = calc_ema(df, fast, column)
    ema_slow = calc_ema(df, slow, column)

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return {
        "macd_line": macd_line,
        "signal_line": signal_line,
        "histogram": histogram,
    }


def calc_rsi(df: pd.DataFrame, period: int = 14,
            column: str = "close") -> pd.Series:
    """RSI 相对强弱指数"""
    if column not in df.columns or df.empty:
        return pd.Series(dtype=float)

    delta = df[column].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    return rsi


def calc_bollinger(df: pd.DataFrame, period: int = 20, std: float = 2.0,
                  column: str = "close") -> Dict[str, pd.Series]:
    """布林带 (Bollinger Bands)

    Returns:
        {middle, upper, lower, bandwidth, %b}
    """
    if column not in df.columns or df.empty:
        return {"middle": pd.Series(), "upper": pd.Series(),
               "lower": pd.Series(), "bandwidth": pd.Series(), "percent_b": pd.Series()}

    middle = calc_sma(df, period, column)
    rolling_std = df[column].rolling(window=period).std()

    upper = middle + rolling_std * std
    lower = middle - rolling_std * std
    bandwidth = (upper - lower) / middle * 100
    percent_b = (df[column] - lower) / (upper - lower)

    return {
        "middle": middle,
        "upper": upper,
        "lower": lower,
        "bandwidth": bandwidth,
        "percent_b": percent_b,
    }


def calc_kdj(df: pd.DataFrame, n: int = 9, m1: int = 3, m2: int = 3) -> Dict[str, pd.Series]:
    """KDJ 随机指标

    Returns:
        {k, d, j}
    """
    if df.empty:
        return {"k": pd.Series(), "d": pd.Series(), "j": pd.Series()}

    high = df["high"] if "high" in df.columns else df["close"]
    low = df["low"] if "low" in df.columns else df["close"]
    close = df["close"]

    lowest_low = low.rolling(window=n).min()
    highest_high = high.rolling(window=n).max()

    rsv = (close - lowest_low) / (highest_high - lowest_low) * 100

    k = rsv.ewm(com=m1 - 1, adjust=False).mean()
    d = k.ewm(com=m2 - 1, adjust=False).mean()
    j = 3 * k - 2 * d

    return {"k": k, "d": d, "j": j}


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """平均真实波幅 (ATR)"""
    if df.empty or "high" not in df.columns:
        return pd.Series(dtype=float)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.ewm(com=period - 1, adjust=False).mean()

    return atr


def calc_obv(df: pd.DataFrame) -> pd.Series:
    """能量潮 (OBV - On-Balance Volume)"""
    if df.empty or "close" not in df.columns:
        return pd.Series(dtype=float)

    close = df["close"]
    volume = df.get("volume", pd.Series(1, index=df.index))

    direction = np.where(close.diff() > 0, 1, np.where(close.diff() < 0, -1, 0))
    obv = (volume * direction).cumsum()

    return obv


def calc_vwap(df: pd.DataFrame) -> pd.Series:
    """成交量加权平均价 (VWAP)"""
    if df.empty or "volume" not in df.columns:
        return pd.Series(dtype=float)

    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    vwap = (typical_price * df["volume"]).cumsum() / df["volume"].cumsum()

    return vwap


# ====== 信号生成 ======

def _get_column(df: pd.DataFrame, candidates: List[str]) -> str:
    """从 DataFrame 中查找匹配的列名（大小写不敏感）"""
    df_cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in df_cols_lower:
            return df_cols_lower[cand.lower()]
    # 回退：返回第一个匹配的列
    for cand in candidates:
        for col in df.columns:
            if cand.lower() in col.lower():
                return col
    return candidates[0]  # 回退，让调用处处理Error


def generate_signals(df: pd.DataFrame,
                    indicators: Dict[str, any]) -> List[Dict]:
    """根据技术指标生成买卖信号

    Returns:
        信号列表 [{type: "buy"/"sell", date, indicator, reason, strength}]
    """
    signals = []
    if df.empty:
        return signals

    close_col = _get_column(df, ["close", "Close", "Adj Close"])
    high_col = _get_column(df, ["high", "High"])
    low_col = _get_column(df, ["low", "Low"])
    volume_col = _get_column(df, ["volume", "Volume"])

    latest_idx = df.index[-1]

    # MACD 信号
    if "macd" in indicators:
        macd = indicators["macd"]
        hist = macd.get("histogram", pd.Series())
        signal_line = macd.get("signal_line", pd.Series())
        if len(hist) >= 2:
            # 金叉/死叉
            if hist.iloc[-1] > 0 and hist.iloc[-2] <= 0:
                signals.append({
                    "type": "buy", "date": str(latest_idx)[:10],
                    "indicator": "MACD",
                    "reason": "MACD 金叉 (柱状图转正)",
                    "strength": min(1.0, abs(float(hist.iloc[-1])) / 10),
                })
            elif hist.iloc[-1] < 0 and hist.iloc[-2] >= 0:
                signals.append({
                    "type": "sell", "date": str(latest_idx)[:10],
                    "indicator": "MACD",
                    "reason": "MACD 死叉 (柱状图转负)",
                    "strength": min(1.0, abs(float(hist.iloc[-1])) / 10),
                })

    # RSI 信号
    if "rsi" in indicators:
        rsi = indicators["rsi"]
        if len(rsi) >= 1:
            rsi_val = float(rsi.iloc[-1])
            if rsi_val < 30:
                signals.append({
                    "type": "buy", "date": str(latest_idx)[:10],
                    "indicator": "RSI",
                    "reason": f"RSI 超卖 ({rsi_val:.1f})",
                    "strength": (30 - rsi_val) / 30,
                })
            elif rsi_val > 70:
                signals.append({
                    "type": "sell", "date": str(latest_idx)[:10],
                    "indicator": "RSI",
                    "reason": f"RSI 超买 ({rsi_val:.1f})",
                    "strength": (rsi_val - 70) / 30,
                })

    # 布林带信号
    if "bollinger" in indicators:
        boll = indicators["bollinger"]
        pb = boll.get("percent_b", pd.Series())
        if len(pb) >= 1 and len(boll.get("lower", pd.Series())) >= 1:
            pb_val = float(pb.iloc[-1])
            close = float(df[close_col].iloc[-1])
            lower = float(boll["lower"].iloc[-1])
            upper = float(boll["upper"].iloc[-1])
            if pb_val < 0.05:
                signals.append({
                    "type": "buy", "date": str(latest_idx)[:10],
                    "indicator": "Bollinger",
                    "reason": f"价格触及布林下轨 (\${close:.2f} < \${lower:.2f})",
                    "strength": 0.7,
                })
            elif pb_val > 0.95:
                signals.append({
                    "type": "sell", "date": str(latest_idx)[:10],
                    "indicator": "Bollinger",
                    "reason": f"价格触及布林上轨 (\${close:.2f} > \${upper:.2f})",
                    "strength": 0.7,
                })

    # MA 交叉信号
    if "ma" in indicators:
        ma = indicators["ma"]
        ma5 = ma.get("ma_5", pd.Series())
        ma20 = ma.get("ma_20", pd.Series())
        if len(ma5) >= 2 and len(ma20) >= 2:
            if ma5.iloc[-1] > ma20.iloc[-1] and ma5.iloc[-2] <= ma20.iloc[-2]:
                signals.append({
                    "type": "buy", "date": str(latest_idx)[:10],
                    "indicator": "MA Cross",
                    "reason": "MA5 上穿 MA20 (短期金叉)",
                    "strength": 0.6,
                })
            elif ma5.iloc[-1] < ma20.iloc[-1] and ma5.iloc[-2] >= ma20.iloc[-2]:
                signals.append({
                    "type": "sell", "date": str(latest_idx)[:10],
                    "indicator": "MA Cross",
                    "reason": "MA5 下穿 MA20 (短期死叉)",
                    "strength": 0.6,
                })

    return signals


def summarize_indicators(indicators: Dict, df: pd.DataFrame) -> Dict:
    """汇总指标当前状态"""
    summary = {}
    latest_idx = df.index[-1] if not df.empty else None

    if "rsi" in indicators and len(indicators["rsi"]) > 0:
        rsi_val = float(indicators["rsi"].iloc[-1])
        if rsi_val < 30:
            status = "超卖 (oversold)"
        elif rsi_val > 70:
            status = "超买 (overbought)"
        elif rsi_val > 50:
            status = "偏强 (bullish)"
        else:
            status = "偏弱 (bearish)"
        summary["RSI"] = f"{rsi_val:.1f} - {status}"

    if "macd" in indicators:
        hist = indicators["macd"].get("histogram", pd.Series())
        if len(hist) > 0:
            hist_val = float(hist.iloc[-1])
            summary["MACD"] = f"{'多头' if hist_val > 0 else '空头'} (柱: {hist_val:.4f})"

    if "ma" in indicators:
        ma5 = indicators["ma"].get("ma_5", pd.Series())
        ma20 = indicators["ma"].get("ma_20", pd.Series())
        if len(ma5) > 0 and len(ma20) > 0:
            trend = "短期多头" if ma5.iloc[-1] > ma20.iloc[-1] else "短期空头"
            summary["MA趋势"] = f"MA5({'↑' if ma5.iloc[-1] > ma5.iloc[-2] else '↓'}) MA20({'↑' if ma20.iloc[-1] > ma20.iloc[-2] else '↓'}) - {trend}"

    if "bollinger" in indicators:
        pb = indicators["bollinger"].get("percent_b", pd.Series())
        if len(pb) > 0:
            pb_val = float(pb.iloc[-1])
            pos = "低位" if pb_val < 0.2 else ("高位" if pb_val > 0.8 else "中位")
            summary["布林带"] = f"%B={pb_val:.2f} ({pos})"

    return summary
