"""Generate real-data V1.3 forecast and V1.4.1 trade validation artifacts.

This utility is intentionally read-only with respect to market providers.  It
uses the existing free Yahoo/yfinance dependency and writes only local report
artifacts.  It never calls an LLM or a broker.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date, datetime, time, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import exchange_calendars
import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.services.us_intraday_forecast import (  # noqa: E402
    build_us_intraday_forecast,
    forecast_report_lines,
    save_forecast_sidecars,
)
from src.services.us_market_data import collect_us_market_data  # noqa: E402
from src.services.us_trade_assistant import (  # noqa: E402
    build_us_trade_analysis,
    build_us_trade_backtest,
    save_trade_sidecars,
    trade_report_lines,
)


def _completed_session(calendar, requested: date | None) -> date:
    now = datetime.now(ZoneInfo("America/New_York"))
    candidate = requested or now.date()
    session = calendar.date_to_session(candidate, direction="previous")
    if requested is None and session.date() == now.date():
        close = calendar.session_close(session).to_pydatetime().astimezone(ZoneInfo("America/New_York"))
        if now < close:
            session = calendar.previous_session(session)
    return session.date()


def _download(symbol: str, end: date) -> tuple[pd.DataFrame, str]:
    start = (pd.Timestamp(end) - pd.DateOffset(years=3)).date()
    try:
        frame = yf.Ticker(symbol).history(
            start=start.isoformat(),
            end=(end + pd.Timedelta(days=1)).isoformat(),
            interval="1d",
            auto_adjust=False,
            actions=True,
            keepna=True,
            timeout=15,
            raise_errors=True,
        )
        if not frame.empty:
            frame.attrs["price_adjustment"] = "split_adjusted"
            frame.attrs["volume_adjustment"] = "split_adjusted"
            return frame, "yahoo_finance"
    except Exception:
        pass
    period1 = int(datetime.combine(start, time(), timezone.utc).timestamp())
    period2 = int(datetime.combine(end + pd.Timedelta(days=1), time(), timezone.utc).timestamp())
    chart_url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={period1}&period2={period2}&interval=1d&events=div%2Csplits&includeAdjustedClose=true"
    )
    try:
        request = Request(chart_url, headers={"User-Agent": "Mozilla/5.0 (compatible; DSA forecast validation)"})
        with urlopen(request, timeout=20) as response:
            result = json.loads(response.read())["chart"]["result"][0]
        quote = result["indicators"]["quote"][0]
        adjusted = result["indicators"].get("adjclose", [{}])[0].get("adjclose") or quote["close"]
        stamps = pd.to_datetime(result["timestamp"], unit="s", utc=True)
        split_events = result.get("events", {}).get("splits", {})
        split_by_day = {}
        for event in split_events.values():
            denominator = float(event.get("denominator") or 0)
            numerator = float(event.get("numerator") or 0)
            if denominator > 0 and numerator > 0:
                # Yahoo action epochs are keyed to the exchange session date;
                # converting midnight-like values to New York can shift them
                # to the previous calendar day. Match daily chart rows in UTC.
                event_day = pd.to_datetime(event["date"], unit="s", utc=True).date()
                split_by_day[event_day] = numerator / denominator
        frame = pd.DataFrame({
            "Open": quote["open"], "High": quote["high"], "Low": quote["low"],
            "Close": quote["close"], "Volume": quote["volume"], "Adj Close": adjusted,
            "Stock Splits": [split_by_day.get(stamp.date(), 0.0)
                             for stamp in stamps],
        }, index=stamps)
        if not frame.empty:
            frame.attrs["price_adjustment"] = "split_adjusted"
            frame.attrs["volume_adjustment"] = "split_adjusted"
            return frame, "yahoo_finance_chart"
    except Exception:
        pass
    url = (
        "https://stooq.com/q/d/l/"
        f"?s={symbol.lower()}.us&i=d&d1={start:%Y%m%d}&d2={end:%Y%m%d}"
    )
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; DSA forecast validation)"})
    with urlopen(request, timeout=20) as response:
        payload = response.read().decode("utf-8", "replace")
    frame = pd.read_csv(io.StringIO(payload), parse_dates=["Date"]).set_index("Date")
    if frame.empty:
        raise RuntimeError("No daily history from Yahoo or Stooq")
    frame["Adj Close"] = frame["Close"]
    frame["Stock Splits"] = 0.0
    # Stooq does not expose a machine-readable adjustment contract here.
    # Keep the raw artifact, but make the forecast fail closed instead of
    # guessing whether historical prices and volume share one split basis.
    frame.attrs["price_adjustment"] = "unknown"
    frame.attrs["volume_adjustment"] = "unknown"
    return frame, "stooq"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbols", nargs="*", default=["NVDA", "TSLA", "AAPL"])
    parser.add_argument("--end", type=date.fromisoformat, help="Last completed XNYS session (YYYY-MM-DD)")
    parser.add_argument("--target-price", type=float, action="append", help="Custom touch target; repeatable")
    parser.add_argument("--input-raw", type=Path, help="Reuse a prior combined .raw_ohlcv.csv without downloading")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "v1_4_1_trade_validation.md")
    args = parser.parse_args()

    calendar = exchange_calendars.get_calendar("XNYS")
    cached = pd.read_csv(args.input_raw, parse_dates=["provider_timestamp"]) if args.input_raw else None
    end = _completed_session(calendar, args.end)
    if cached is not None and args.end is None:
        symbol_maxima = cached.groupby(cached["symbol"].str.upper())["provider_timestamp"].max()
        end = min(stamp.date() for stamp in symbol_maxima)
    next_session = calendar.next_session(pd.Timestamp(end)).date()
    generated_at = datetime.now(timezone.utc).isoformat()
    forecasts = []
    trade_analyses = []
    raw_histories = []
    failures = []
    for raw_symbol in args.symbols:
        symbol = raw_symbol.strip().upper()
        if not symbol:
            continue
        try:
            if cached is not None:
                selected = cached.loc[cached["symbol"].str.upper() == symbol].copy()
                if selected.empty:
                    raise RuntimeError("Symbol is absent from input raw history")
                source = str(selected["source"].iloc[0])
                daily = selected.drop(columns=["symbol", "source"]).set_index("provider_timestamp")
                daily = daily.loc[pd.to_datetime(daily.index).date <= end]
                daily.attrs["price_adjustment"] = "split_adjusted"
                daily.attrs["volume_adjustment"] = "split_adjusted"
            else:
                daily, source = _download(symbol, end)
            raw = daily.copy()
            raw.insert(0, "symbol", symbol)
            raw.insert(1, "source", source)
            raw.index.name = "provider_timestamp"
            raw_histories.append(raw.reset_index())
            phase = {
                "phase": "premarket",
                "market_local_time": datetime.combine(next_session, time(8), ZoneInfo("America/New_York")).isoformat(),
                "session_date": next_session.isoformat(),
                "effective_daily_bar_date": end.isoformat(),
                "is_trading_day": True,
            }
            market_data = collect_us_market_data(
                symbol,
                phase,
                lambda interval, _end: daily if interval == "1d" else pd.DataFrame(),
                calendar,
            )
            market_data["source"] = source
            market_data["quote"] = {
                "status": "unavailable",
                "provider": "validation_daily_history_only",
                "reported_delay_minutes": None,
                "observed_age_seconds": None,
                "provider_timestamp": None,
            }
            forecast = build_us_intraday_forecast(
                market_data,
                forecast_date=next_session.isoformat(),
                generated_at=generated_at,
                target_prices=args.target_price,
            )
            forecasts.append(forecast)
            trade_analysis = build_us_trade_analysis(
                market_data,
                forecast,
                {
                    "status": "search_unavailable",
                    "verification_status": "not_independently_verified",
                    "latest_news_event_count": 0,
                    "articles": [],
                },
                generated_at=generated_at,
            )
            trade_analysis["strategy_backtest"] = build_us_trade_backtest(market_data)
            trade_analyses.append(trade_analysis)
        except Exception as exc:  # validation utility: continue other symbols
            detail = " ".join(str(exc).split())[:200]
            failures.append(f"{symbol}: {type(exc).__name__}: {detail}")

    lines = [
        "# V1.4.1 real historical trade-assistance validation",
        "",
        f"- Generated at (UTC): {generated_at}",
        f"- Last completed XNYS session: {end.isoformat()}",
        f"- Forecast session: {next_session.isoformat()}",
        "- Source: Yahoo Finance via yfinance or same-source chart fallback (free, no key)",
        "- These are real historical-bar backtests, not simulated fixtures and not investment advice.",
        "- Point-in-time historical news was unavailable; live signals are withheld and news is excluded from strategy backtests.",
    ]
    for forecast, trade_analysis in zip(forecasts, trade_analyses):
        lines.extend(forecast_report_lines(forecast, "en"))
        lines.extend(trade_report_lines(trade_analysis, "en"))
    if failures:
        lines.extend(("", "## Download failures", *(f"- {failure}" for failure in failures)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_forecast_sidecars(
        str(args.output),
        [SimpleNamespace(us_price_forecast=forecast) for forecast in forecasts],
    )
    save_trade_sidecars(
        str(args.output),
        [SimpleNamespace(us_trade_analysis=analysis) for analysis in trade_analyses],
    )
    if raw_histories:
        pd.concat(raw_histories, ignore_index=True).to_csv(
            args.output.with_suffix(".raw_ohlcv.csv"), index=False,
        )
    print(args.output)
    print(f"completed={len(forecasts)} failed={len(failures)}")
    return 0 if forecasts and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
