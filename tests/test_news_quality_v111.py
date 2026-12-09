import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

from src.services.news_quality import assess_news_claims, attach_translations, news_prompt, publication_window
from src.services.news_report import append_news_report, build_news_report, save_news_sidecar
from src.services.us_report_quality import apply_us_report_quality, assess_us_quote, check_trade_levels, next_us_check


NOW = datetime(2026, 12, 4, 22, tzinfo=timezone.utc)  # Friday, 17:00 New York
FRIDAY = {
    "market": "us", "phase": "postmarket", "market_local_time": "2026-12-04T17:00:00-05:00",
    "session_date": "2026-12-04", "is_trading_day": True,
}
HEADLINE = "Nvidia signs chip supply agreement with Acme"
EXCERPT = "Nvidia signed a chip supply agreement with Acme. Terms were not disclosed."


def article(url, title=HEADLINE, *, published=NOW - timedelta(hours=2), snippet=EXCERPT):
    return SimpleNamespace(
        url=url, title=title, source="", snippet=snippet, relevance_category="direct_company_news",
        relevance_score=90, relevance_reasons=["Nvidia"],
        published_date=published.isoformat() if isinstance(published, datetime) else published,
    )


def evidence(*items):
    response = SimpleNamespace(provider="Tavily", success=True, results=items)
    return build_news_report(
        (("latest_news", response),), search_available=True, title_key=str.casefold, as_of=NOW,
    )


def test_publication_windows_and_republished_prior_year_rating():
    cases = ((24, "24h"), (25, "72h"), (72, "72h"), (73, "7d"), (168, "7d"), (169, "historical"))
    for hours, bucket in cases:
        assert publication_window((NOW - timedelta(hours=hours)).isoformat(), HEADLINE, NOW) == bucket
    assert publication_window("2026-12-04", HEADLINE, NOW) == "72h"
    assert publication_window("2026-12-04T09:00:00", HEADLINE, NOW) == "unknown"
    assert publication_window((NOW + timedelta(minutes=1)).isoformat(), HEADLINE, NOW) == "unknown"
    assert publication_window(NOW.isoformat(), "Nvidia analyst rating", NOW, context="Set in 2025") == "historical"


def test_provenance_event_grouping_and_scoring():
    report = evidence(
        article("https://www.reuters.com/nvidia/acme"),
        article("https://www.bloomberg.com/news/acme", "Nvidia signs chip supply agreement with Acme group"),
        article("https://www.reuters.com/nvidia/rating", "Nvidia price target based on 2025 rating"),
        article("https://www.facebook.com/nvidia/acme", "Rumor: Nvidia allegedly ended the Acme contract"),
        article("https://polymarket.com/nvidia", "Will Nvidia launch an Acme accelerator?"),
        article("https://investor.nvidia.com/financials", "Nvidia investor event", published=None),
        article("https://www.sec.gov/Archives/edgar/data/1/2/filing.htm", "Nvidia files quarterly disclosure"),
        article("https://www.reuters.com.example.invalid/nvidia/acme", "Nvidia signs separate contract", published=None),
    )
    rows = report["articles"]
    assert len(rows) == 7
    event = next(row for row in rows if row["source_record"]["title"] == HEADLINE)
    assert event["related_sources"][0]["provenance"]["type"] == "established_media"
    assert report["latest_news_event_count"] == 2
    assert {row["provenance"]["type"] for row in rows} == {
        "established_media", "social", "prediction_market", "company_ir_candidate", "regulatory_filing", "other",
    }
    assert next(row["window"] for row in rows if "2025" in row["source_record"]["title"]) == "historical"
    assert next(row["provenance"]["claim_type"] for row in rows if row["provenance"]["type"] == "social") == "unverified_allegation"
    prompt = news_prompt(report)
    assert event["evidence_id"] in prompt
    assert "allegedly" not in prompt and "2025 rating" not in prompt
    assert "investor event" not in prompt


def test_translation_and_claims_require_exact_source_anchors():
    report = evidence(article("https://www.reuters.com/nvidia/acme"))
    row = report["articles"][0]
    key = row["evidence_id"]
    translated = {"id": key, "title_zh": "英伟达与 Acme 签署芯片供应协议",
                  "summary_zh": "报道说协议条款未披露", "quote": "Terms were not disclosed."}
    attach_translations(report, json.dumps([{**translated, "summary_zh": "金额 20 亿美元"}]))
    assert row["ai_summary"] is None
    attach_translations(report, json.dumps([{**translated, "quote": "Company confirmed a price."}]))
    assert row["ai_summary"] is None
    attach_translations(report, json.dumps([translated]))
    assert row["ai_summary"]["source_quote"] == "Terms were not disclosed."
    claims = assess_news_claims(report, f"签署协议 [{key}] 「Nvidia signed a chip supply agreement with Acme.」\n"
                                f"上涨 50% [{key}] 「Terms were not disclosed.」\n"
                                f"已获监管批准 [{key}]\n董事长已被起诉 [NEWS-000000000000]")
    assert [item["status"] for item in claims] == ["cited_ai_inference", "unverified", "unverified", "unverified"]
    english = assess_news_claims(report, f"Agreement signed [{key}] 「Terms were not disclosed.」. Company went bankrupt.")
    assert [item["status"] for item in english] == ["cited_ai_inference", "unverified"]


def test_fallback_and_delayed_quotes_cannot_become_premarket_quotes():
    context = {**FRIDAY, "phase": "premarket", "market_local_time": "2026-12-04T08:00:00-05:00"}
    quote = {"price": 100, "source": "fallback", "quote_date": "2026-12-03"}
    assert assess_us_quote(quote, context)["status"] == "fallback"
    assert assess_us_quote({**quote, "source": "market_feed"}, context)["status"] == "delayed"
    assert assess_us_quote({"source": "market_feed", "price": 100}, context)["status"] == "unverified"
    delayed = {"price": 100, "source": "market_feed", "provider_timestamp": "2026-12-03T16:00:00-05:00"}
    assert assess_us_quote(delayed, context)["status"] == "delayed"
    assert assess_us_quote(
        {**delayed, "provider_timestamp": "2026-12-04T07:58:00-05:00"}, context,
    )["status"] == "realtime"
    assert assess_us_quote({}, context)["status"] == "unavailable"


def test_trade_level_order_reward_risk_and_ma_reference():
    points = {"ideal_buy": "MA20: 100"}
    assert check_trade_levels(points, {"ideal_buy": 100, "stop_loss": 95, "take_profit": 111}, {"ma20": 100}) == []
    assert "stop_entry_target_order" in check_trade_levels(
        points, {"ideal_buy": 100, "stop_loss": 102, "take_profit": 111}, {"ma20": 100},
    )
    assert "reward_risk_below_1" in check_trade_levels(
        points, {"ideal_buy": 100, "stop_loss": 94, "take_profit": 103}, {"ma20": 100},
    )
    assert "indicator_mismatch_ideal_buy" in check_trade_levels(
        points, {"ideal_buy": 100, "stop_loss": 95, "take_profit": 111}, {"ma20": 117},
    )


def test_us_report_from_evidence_and_quote_through_markdown_and_json(tmp_path):
    report = evidence(article("https://www.reuters.com/nvidia/acme"),
                      article("https://www.bloomberg.com/news/acme", HEADLINE + " group"),
                      article("https://investor.nvidia.com/earnings", "Nvidia earnings webcast", published=None))
    result = SimpleNamespace(
        code="NVDA", query_id="us-offline-regression", news_evidence=report, current_price=125,
        change_pct=2, report_language="zh", dashboard={
            "phase_decision": {"next_check_time": "2026-12-05T09:30:00-05:00"},
            "battle_plan": {"sniper_points": {"ideal_buy": "$125", "stop_loss": "$120", "take_profit": "$130"}},
        },
    )
    quality = assess_us_quote({"source": "fallback", "quote_date": "2026-12-03", "price": 125}, FRIDAY)
    apply_us_report_quality(result, quality, FRIDAY, lambda *args: (), lambda *args: date(2026, 12, 7), {})
    report["market_data_quality"] = quality
    report["analysis_claims"] = assess_news_claims(report, "一项没有来源的重大并购")
    path = tmp_path / "NVDA.md"
    path.write_text(append_news_report("# NVDA", [result], "zh"), encoding="utf-8")
    save_news_sidecar(path, [result])
    markdown = path.read_text(encoding="utf-8")
    stock, = json.loads(path.with_suffix(".news.json").read_text(encoding="utf-8"))["stocks"]
    assert "回退行情" in markdown and "发布时间未知" in markdown and "未核实" in markdown
    assert "https://www.bloomberg.com/news/acme" in markdown
    assert "$125" not in markdown and "2026-12-05" not in markdown
    assert result.current_price is None and "sniper_points" not in result.dashboard["battle_plan"]
    assert stock["market_data_quality"]["next_check_time"] == "2026-12-07T09:30:00-05:00"
    assert stock["latest_news_event_count"] == 1
    assert next_us_check(FRIDAY, lambda *args: None, lambda *args: None) is None
    assert next_us_check(FRIDAY, lambda *args: (), lambda *args: date(2026, 12, 5)) is None


def test_next_check_uses_xnys_holidays_and_dst():
    from src.core.trading_calendar import get_next_trading_date, get_trading_dates

    scenarios = (
        ("2026-12-04T17:00:00-05:00", "2026-12-07T09:30:00-05:00"),
        ("2026-04-02T17:00:00-04:00", "2026-04-06T09:30:00-04:00"),
        ("2026-03-06T17:00:00-05:00", "2026-03-09T09:30:00-04:00"),
        ("2026-03-09T08:00:00-04:00", "2026-03-09T09:30:00-04:00"),
    )
    for market_time, expected in scenarios:
        assert next_us_check(
            {"market_local_time": market_time}, get_trading_dates, get_next_trading_date,
        ) == expected
