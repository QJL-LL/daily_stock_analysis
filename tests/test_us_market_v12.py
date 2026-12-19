import csv
import json
import math
import sys
from datetime import datetime
from statistics import stdev
from types import SimpleNamespace
from unittest.mock import patch

import exchange_calendars
import pandas as pd
import pytest

from src.services.news_report import append_news_report
from src.services.us_market_data import collect_us_market_data, save_market_sidecars
from src.services.us_quant import calculate_daily, volume_label
from src.services.us_report_quality import (
    apply_us_report_quality, assess_us_quote, enforce_us_public_decision, project_us_quant, public_score,
)


XNYS = exchange_calendars.get_calendar("XNYS")
PHASE = {
    "phase": "intraday", "market_local_time": "2026-12-07T10:00:00-05:00",
    "session_date": "2026-12-07", "effective_daily_bar_date": "2026-12-04", "is_trading_day": True,
}


def _frames():
    sessions = XNYS.sessions_in_range("2024-12-04", "2026-12-07")
    close = [100 + index for index in range(len(sessions))]
    vols = [100] * len(sessions)
    vols[-2] = 84
    daily = pd.DataFrame({
        "Open": close, "High": [n + 2 for n in close], "Low": [n - 2 for n in close],
        "Close": close, "Volume": vols, "Adj Close": [n * 0.98 for n in close],
        "Stock Splits": [0.0] * len(sessions),
    }, index=sessions)
    intraday_stamps = pd.DatetimeIndex(["2026-12-07 08:00", "2026-12-07 09:30", "2026-12-07 09:35",
                                       "2026-12-07 09:40", "2026-12-07 09:45", "2026-12-07 09:50",
                                       "2026-12-07 09:55", "2026-12-07 10:00"]).tz_localize("America/New_York")
    ticks = pd.DataFrame({"Open": 101, "High": 103, "Low": 99, "Close": 101, "Volume": 30}, index=intraday_stamps)
    for frame in (daily, ticks):
        frame.attrs["price_adjustment"] = "split_adjusted"
        frame.attrs["volume_adjustment"] = "split_adjusted"
    return {"1d": daily, "5m": ticks}


def _collect(frames, calendar=XNYS):
    return collect_us_market_data("NVDA", PHASE, lambda interval, end: frames.get(interval), calendar)


def test_indicator_fixed_arithmetic_and_wilder_benchmarks():
    data = _collect(_frames())
    rows, result = data["series"]["1d"]["rows"], data["indicators"]
    assert data["series"]["1d"]["complete_last_year"]
    assert data["daily_indicators_date"] == "2026-12-04"
    assert rows[-1]["close"] != rows[-1]["adj_close"]
    assert rows[-1]["split_ratio"] == 0.0
    c = rows[-1]["close"]
    for n in (5, 10, 20, 60, 120, 200):
        assert result[f"ma{n}"] == pytest.approx(c - (n - 1) / 2)
    for n in (12, 26):
        assert result[f"ema{n}"] == pytest.approx(c - (n - 1) / 2)
    assert result["rsi14"] == 100 and result["adx14"] == 100
    assert result["macd"] == pytest.approx(7)
    assert result["macd_signal"] == pytest.approx(7)
    assert result["macd_histogram"] == pytest.approx(0, abs=1e-10)
    assert result["atr14"] == 4
    assert result["bollinger_upper"] == pytest.approx(c - 9.5 + 2 * math.sqrt((20**2 - 1) / 12))
    assert result["bollinger_lower"] == pytest.approx(c - 9.5 - 2 * math.sqrt((20**2 - 1) / 12))
    assert result["volatility20_annualized"] == pytest.approx(stdev(math.log(n / (n - 1)) for n in range(int(c - 19), int(c + 1))) * math.sqrt(252))
    assert result["volume_ratio20"] == pytest.approx(0.84) and volume_label(0.84) == "正常"
    assert result["support"] < c < result["resistance"]
    assert rows[-1]["gap_pct"] == pytest.approx(100 / (c - 1))
    assert rows[0]["atr14"] is None and rows[0]["gap_pct"] is None
    assert data["vwap"]["value"] == pytest.approx(101)


def test_missing_or_invalid_bars_do_not_fabricate_statistics():
    frames = _frames()
    frames["1d"] = frames["1d"].drop(pd.Timestamp("2026-12-03"))
    frames["5m"] = frames["5m"].drop(frames["5m"].index[2])
    data = _collect(frames)
    assert data["series"]["1d"]["status"] == "partial"
    assert "2026-12-03" in data["series"]["1d"]["missing_sessions_last_year"]
    assert data["indicators"]["ma5"] is None and data["indicators"]["gap_pct"] is None
    assert data["vwap"] is None and data["series"]["15m"]["status"] == "unavailable"
    frames["1d"].loc["2026-12-04", "Low"] = 999999
    assert _collect(frames)["indicators"] == {}


def test_wilder_flat_and_late_ema_seed():
    rows = [{"session_date": f"row-{i}", "open": 100, "high": 100, "low": 100, "close": 100, "volume": 0}
            for i in range(35)]
    values, _ = calculate_daily(rows, [row["session_date"] for row in rows])
    assert values["rsi14"] == 50 and values["adx14"] == 0
    assert values["atr14"] == 0 and values["volume_ratio20"] is None
    assert values["support"] is None and values["resistance"] is None
    assert values["ma60"] is None and values["macd_signal"] == 0


def test_provider_time_delay_and_regular_or_extended_phase():
    timed = {"price": 129.86, "currency": "USD", "source": "yahoo_finance", "quote_session": "regular",
             "provider_timestamp": "2026-12-07T09:59:00-05:00", "delay_minutes": 0}
    assert assess_us_quote(timed, PHASE)["status"] == "realtime"
    assert assess_us_quote({**timed, "delay_minutes": 15}, PHASE)["status"] == "delayed"
    assert assess_us_quote({**timed, "delay_minutes": None}, PHASE)["status"] == "unverified"
    assert assess_us_quote({**timed, "quote_session": "premarket"}, PHASE)["status"] == "unverified"
    post = {**PHASE, "phase": "postmarket", "market_local_time": "2026-12-07T17:00:00-05:00"}
    extended = {**timed, "quote_session": "postmarket", "provider_timestamp": "2026-12-07T16:59:00-05:00"}
    assert assess_us_quote(extended, post)["status"] == "realtime"
    assert assess_us_quote({"source": "stooq", "price": 129.86, "quote_date": "2026-12-04"}, PHASE)["provider_timestamp"] is None


def test_yahoo_adapter_matches_provider_snapshot_and_history_arguments():
    from data_provider.yfinance_fetcher import YfinanceFetcher

    stamp = datetime.fromisoformat("2026-12-07T08:00:00-05:00")
    payload = {"marketState": "PRE", "preMarketPrice": 129.86, "preMarketTime": stamp.timestamp(),
               "regularMarketPrice": 126, "currency": "USD", "exchangeDataDelayedBy": 0}
    quote = YfinanceFetcher._us_timed_quote("NVDA", payload).to_dict()
    assert quote["price"] == 129.86
    assert quote["quote_session"] == "premarket"
    assert datetime.fromisoformat(quote["provider_timestamp"]) == stamp
    assert YfinanceFetcher._us_timed_quote("NVDA", {**payload, "preMarketTime": None}) is None
    assert YfinanceFetcher._us_timed_quote("NVDA", {**payload, "currency": "CAD"}) is None
    calls = []
    returned = []
    def history(**kwargs):
        calls.append(("NVDA", kwargs))
        frame = pd.DataFrame()
        returned.append(frame)
        return frame
    with patch.dict(sys.modules, yfinance=SimpleNamespace(Ticker=lambda symbol: SimpleNamespace(
        history=history,
    ))):
        fetcher = YfinanceFetcher()
        fetcher.get_us_market_history("NVDA", "1d", stamp.date())
        fetcher.get_us_market_history("NVDA", "60m", stamp.date())
    assert calls[0][1]["end"] == "2026-12-08" and calls[0][1]["auto_adjust"] is False
    assert calls[1][1]["interval"] == "60m" and calls[1][1]["prepost"] is True
    assert all(frame.attrs == {
        "price_adjustment": "split_adjusted", "volume_adjustment": "split_adjusted",
    } for frame in returned)


def test_us_relevance_treats_secondary_company_mentions_as_background():
    from src.search_service import SearchResult, SearchService

    def category(title):
        article = SearchResult(title=title, snippet="Nvidia NVDA announces earnings and guidance.",
                               url="https://provider.example/news", source="provider.example")
        return SearchService._score_news_relevance(
            article, stock_code="NVDA", stock_name="Nvidia",
        ).relevance_category

    assert category("Nvidia announces quarterly results") == "direct_company_news"
    assert category("TSMC expands chip shipments as Nvidia forecasts demand") == "sector_related_news"
    assert category("Nvidia supplier announces its own earnings") == "sector_related_news"
    assert category("Fed cuts rates while Nvidia shares climb") == "macro_market_news"


def test_yahoo_daily_reference_does_not_block_configured_backup(monkeypatch):
    from data_provider.base import DataFetcherManager
    from data_provider.realtime_types import RealtimeSource, UnifiedRealtimeQuote

    manager = DataFetcherManager.__new__(DataFetcherManager)
    daily = UnifiedRealtimeQuote("NVDA", price=129.86, quote_session="daily_reference")
    alternative = UnifiedRealtimeQuote("NVDA", price=130, source=RealtimeSource.LONGBRIDGE)
    monkeypatch.setattr("src.config.get_config", lambda: SimpleNamespace(enable_realtime_quote=True))
    monkeypatch.setattr(manager, "_longbridge_preferred", lambda: False)
    monkeypatch.setattr(manager, "_us_realtime_source_order", lambda **_: ["YfinanceFetcher", "LongbridgeFetcher"])
    monkeypatch.setattr(manager, "_supplement_quote", lambda _code, quote, *_a, **_kw: quote)
    monkeypatch.setattr(manager, "_try_fetcher_quote",
                        lambda _code, provider, **_: daily if provider == "YfinanceFetcher" else alternative)
    assert manager.get_realtime_quote("NVDA") is alternative
    monkeypatch.setattr(manager, "_try_fetcher_quote",
                        lambda _code, provider, **_: daily if provider == "YfinanceFetcher" else None)
    assert manager.get_realtime_quote("NVDA") is daily


def test_fallback_report_watch_only_and_auditable_csv_json(tmp_path):
    evidence = {"status": "empty", "articles": [], "latest_news_event_count": 0,
                "analysis_claims": [{"status": "unverified", "text": "立即卖出，重大利空"}]}
    result = SimpleNamespace(
        code="NVDA", query_id="synthetic-offline", report_language="zh", sentiment_score=15,
        analysis_summary="立即卖出", operation_advice="止损", current_price=129.86, news_evidence=evidence,
        dashboard={"core_conclusion": {"one_sentence": "立即卖出", "position_advice": {"has_position": "止损"}},
                   "battle_plan": {"sniper_points": {"stop_loss": "123元"}}},
    )
    quote = assess_us_quote({"price": 129.86, "source": "fallback", "quote_provider": "yahoo_finance"}, PHASE)
    market = _collect(_frames())
    project_us_quant(result, market, quote)
    apply_us_report_quality(result, quote, PHASE, lambda *args: (), lambda *args: None, market["indicators"])
    enforce_us_public_decision(result, quote, evidence)
    evidence["market_data_quality"] = quote
    md = append_news_report(f"# NVDA\n\n{result.analysis_summary}", [result], "zh")
    assert "立即卖出" not in md and "123元" not in md and "重大利空" not in md
    assert "0.8400 · 正常" in md and "评分暂停" in md and "USD 129.86" in md
    assert result.action == "watch" and result.sentiment_score == 50
    assert public_score(result) is None
    assert result.dashboard["battle_plan"] == {}
    assert all("止损" not in value for value in result.dashboard["core_conclusion"]["position_advice"].values())
    assert result.current_price is None and quote["provider_timestamp"] is None
    doc = tmp_path / "report.md"
    doc.write_text(md, encoding="utf-8")
    save_market_sidecars(doc, [result])
    payload = json.loads(doc.with_suffix(".market.json").read_text(encoding="utf-8"))
    with doc.with_suffix(".ohlcv.csv").open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    assert len(records) == sum(len(entry["rows"]) for entry in payload["stocks"][0]["series"].values())
    assert records[0]["timestamp"] == "" and records[0]["currency"] == "USD"
    assert any(row["market_phase"] == "premarket" for row in records)
    assert all(row["bar_end"] <= datetime.fromisoformat(PHASE["market_local_time"]).astimezone(
        datetime.fromisoformat("2026-12-07T15:00:00+00:00").tzinfo,
    ).isoformat() for row in records if row["bar_end"])
