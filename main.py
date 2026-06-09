"""
📈 智能股票分析系统 - 主人口
Smart stock analysis with technical indicators, AI prediction, and automated reporting.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from stock_analysis.analyzer import StockAnalyzer


def main():
    parser = argparse.ArgumentParser(
        description="📈 智能股票分析系统 - Stock Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例 (Examples):
  # 分析单只股票
  python main.py analyze AAPL --period 6mo

  # 技术指标分析
  python main.py technical TSLA --indicators macd,rsi,bollinger

  # AI 趋势预测
  python main.py predict NVDA --days 30

  # 扫描选股
  python main.py scan --sector tech --criteria volume_surge,oversold

  # 生成每日报告
  python main.py report --watchlist AAPL,TSLA,MSFT,GOOGL,AMZN

  # 启动仪表盘
  python main.py dashboard --port 8888
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # === analyze: 综合分析 ===
    analyze_parser = subparsers.add_parser("analyze", help="综合分析一只股票")
    analyze_parser.add_argument("symbol", help="股票代码")
    analyze_parser.add_argument("--period", default="6mo",
                              choices=["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "max"])
    analyze_parser.add_argument("--interval", default="1d",
                              choices=["1m", "5m", "15m", "30m", "1h", "1d", "1wk"])
    analyze_parser.add_argument("--chart", action="store_true", help="显示K线图表")
    analyze_parser.add_argument("--export", help="导出JSON报告路径")
    analyze_parser.add_argument("--ai", action="store_true", help="启用AI分析")

    # === technical: 技术指标 ===
    tech_parser = subparsers.add_parser("technical", help="技术指标分析")
    tech_parser.add_argument("symbol")
    tech_parser.add_argument("--indicators", default="macd,rsi,bollinger,ma",
                           help="技术指标(逗号分隔)")
    tech_parser.add_argument("--period", default="3mo")
    tech_parser.add_argument("--chart", action="store_true", help="显示指标图表")

    # === predict: AI预测 ===
    pred_parser = subparsers.add_parser("predict", help="AI趋势预测")
    pred_parser.add_argument("symbol")
    pred_parser.add_argument("--days", type=int, default=30, help="预测天数")
    pred_parser.add_argument("--model", default="lstm",
                           choices=["lstm", "transformer", "prophet", "ensemble"])
    pred_parser.add_argument("--confidence", action="store_true", help="显示置信区间")
    pred_parser.add_argument("--chart", action="store_true")

    # === scan: 市场扫描选股 ===
    scan_parser = subparsers.add_parser("scan", help="市场扫描选股")
    scan_parser.add_argument("--sector", help="行业板块")
    scan_parser.add_argument("--criteria", default="volume_surge",
                           help="选股条件: volume_surge,oversold,overbought,breakout,golden_cross,strong_momentum")
    scan_parser.add_argument("--market", default="us", choices=["us", "cn", "hk", "jp", "eu"])
    scan_parser.add_argument("--top", type=int, default=20, help="返回前N只")
    scan_parser.add_argument("--export", help="导出CSV路径")

    # === report: 生成报告 ===
    report_parser = subparsers.add_parser("report", help="生成分析报告")
    report_parser.add_argument("--watchlist", default="AAPL,TSLA,MSFT,GOOGL,AMZN",
                             help="关注列表(逗号分隔)")
    report_parser.add_argument("-o", "--output", default="stock_report.html", help="输出文件")
    report_parser.add_argument("--format", default="html",
                             choices=["html", "pdf", "md", "json"])
    report_parser.add_argument("--email", help="发送报告到邮箱")

    # === dashboard: 启动Web仪表盘 ===
    dash_parser = subparsers.add_parser("dashboard", help="启动实时监控仪表盘")
    dash_parser.add_argument("--port", type=int, default=8888)
    dash_parser.add_argument("--host", default="127.0.0.1")
    dash_parser.add_argument("--watchlist", default="AAPL,TSLA,MSFT")
    dash_parser.add_argument("--refresh", type=int, default=60, help="刷新间隔(秒)")

    # === portfolio: 持仓管理 ===
    portfolio_parser = subparsers.add_parser("portfolio", help="持仓管理")
    portfolio_parser.add_argument("action", choices=["add", "remove", "list", "summary", "risk"])
    portfolio_parser.add_argument("--symbol")
    portfolio_parser.add_argument("--shares", type=float)
    portfolio_parser.add_argument("--price", type=float)
    portfolio_parser.add_argument("--export", help="导出路径")

    # === news: 相关新闻 ===
    news_parser = subparsers.add_parser("news", help="获取相关新闻与情绪分析")
    news_parser.add_argument("symbol", nargs="?", help="股票代码(留空查看市场新闻)")
    news_parser.add_argument("--limit", type=int, default=10)
    news_parser.add_argument("--sentiment", action="store_true", help="显示情绪分析")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    analyzer = StockAnalyzer()

    if args.command == "analyze":
        print(f"📊 分析 {args.symbol}...")
        result = analyzer.analyze(
            symbol=args.symbol,
            period=args.period,
            interval=args.interval,
            show_chart=args.chart,
            export_path=args.export,
            use_ai=args.ai,
        )
        analyzer.print_analysis(result)

    elif args.command == "technical":
        indicators = args.indicators.split(",")
        print(f"📐 计算 {args.symbol} 技术指标: {args.indicators}")
        result = analyzer.technical_analysis(
            symbol=args.symbol,
            indicators=indicators,
            period=args.period,
            show_chart=args.chart,
        )
        analyzer.print_technical(result)

    elif args.command == "predict":
        print(f"🔮 AI预测 {args.symbol} 未来 {args.days} 天走势...")
        result = analyzer.predict(
            symbol=args.symbol,
            days=args.days,
            model=args.model,
            show_confidence=args.confidence,
            show_chart=args.chart,
        )
        analyzer.print_prediction(result)

    elif args.command == "scan":
        print(f"🔍 扫描市场: {args.criteria}")
        results = analyzer.scan(
            sector=args.sector,
            criteria=args.criteria,
            market=args.market,
            top=args.top,
            export_path=args.export,
        )
        analyzer.print_scan_results(results)

    elif args.command == "report":
        watchlist = args.watchlist.split(",")
        print(f"📝 生成报告 - 关注列表: {watchlist}")
        report_path = analyzer.generate_report(
            watchlist=watchlist,
            output=args.output,
            format=args.format,
            email=args.email,
        )
        print(f"✅ 报告已保存到: {report_path}")

    elif args.command == "dashboard":
        print(f"📊 启动仪表盘: http://{args.host}:{args.port}")
        analyzer.launch_dashboard(
            host=args.host,
            port=args.port,
            watchlist=args.watchlist.split(","),
            refresh_interval=args.refresh,
        )

    elif args.command == "portfolio":
        analyzer.portfolio_action(args)

    elif args.command == "news":
        symbol = args.symbol if args.symbol else ""
        analyzer.fetch_news(symbol=symbol, limit=args.limit, sentiment=args.sentiment)


if __name__ == "__main__":
    main()
