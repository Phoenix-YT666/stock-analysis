"""股票分析报告生成器"""
from typing import List, Dict, Optional
from pathlib import Path
from datetime import datetime
import json


class ReportGenerator:
    def __init__(self):
        pass

    def generate_html(self, analyses: Dict[str, Dict], watchlist: List[str]) -> str:
        """生成 HTML 报告"""
        now = datetime.now().strftime("%Y-%m-%d %H:%M")

        rows = ""
        for symbol in watchlist:
            a = analyses.get(symbol, {})
            if not a:
                continue
            price = a.get("price", "N/A")
            change = a.get("change", 0)
            risk = a.get("risk_level", "medium")
            rec = a.get("recommendation", "hold")

            change_class = "positive" if change > 0 else "negative"
            rows += f"""
        <tr>
            <td><strong>{symbol}</strong></td>
            <td>${price}</td>
            <td class="{change_class}">{change:+.2f}%</td>
            <td>{risk}</td>
            <td>{rec}</td>
        </tr>"""

        html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>股票分析报告 - {now}</title>
<style>
body {{ font-family: -apple-system, sans-serif; max-width: 900px; margin: 0 auto; padding: 20px; background: #0d1117; color: #c9d1d9; }}
h1 {{ color: #58a6ff; }}
table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
th, td {{ padding: 10px 15px; text-align: left; border-bottom: 1px solid #21262d; }}
th {{ background: #161b22; }}
.positive {{ color: #3fb950; }}
.negative {{ color: #f85149; }}
.disclaimer {{ margin-top: 30px; padding: 15px; background: #161b22; border-radius: 6px; font-size: 0.85em; color: #8b949e; }}
</style>
</head>
<body>
<h1>📈 股票分析报告</h1>
<p>生成时间: {now}</p>
<table>
<tr><th>股票</th><th>价格</th><th>涨跌</th><th>风险</th><th>建议</th></tr>
{rows}
</table>
<div class="disclaimer">⚠️ 此报告仅供参考，不构成投资建议。投资有风险，入市需谨慎。</div>
</body>
</html>"""
        return html

    def generate_markdown(self, analyses: Dict[str, Dict], watchlist: List[str]) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = [f"# 📈 股票分析报告", f"", f"生成时间: {now}", f""]

        for symbol in watchlist:
            a = analyses.get(symbol, {})
            if not a:
                continue
            lines.append(f"## {symbol}")
            lines.append(f"- 价格: ${a.get('price', 'N/A')}")
            lines.append(f"- 涨跌: {a.get('change', 0):+.2f}%")
            lines.append(f"- 风险: {a.get('risk_level', 'N/A')}")
            if a.get("recommendation"):
                lines.append(f"- 建议: {a['recommendation']}")
            lines.append("")

        lines.append("---")
        lines.append("⚠️ 仅供参考，不构成投资建议。")
        return "\n".join(lines)

    def plot_chart(self, df, indicators: Dict, symbol: str) -> Optional[bytes]:
        """用 mplfinance 绘制 K 线图，返回 PNG bytes"""
        try:
            import mplfinance as mpf
            import matplotlib.pyplot as plt

            # 准备均线叠加
            add_plots = []
            if "ma" in indicators:
                mas = indicators["ma"]
                for name in ["ma_5", "ma_20", "ma_60"]:
                    if name in mas:
                        add_plots.append(mpf.make_addplot(mas[name]))

            fig, axes = mpf.plot(
                df[-60:],
                type="candle",
                style="charles",
                title=f"{symbol}",
                volume=True,
                addplot=add_plots if add_plots else None,
                returnfig=True,
            )

            import io
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
            plt.close(fig)
            return buf.getvalue()
        except Exception as e:
            print(f"  ⚠️ 绘图失败: {e}")
            return None
