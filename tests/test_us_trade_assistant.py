from copy import deepcopy

import pytest

from src.services.us_trade_assistant import build_us_trade_analysis
from tests.test_us_intraday_forecast import _market_data
from src.services.us_intraday_forecast import build_us_intraday_forecast


def _inputs():
    market = _market_data()
    market["indicators"].update({
        "ma20": 118.0,
        "ma60": 112.0,
        "rsi14": 58.0,
        "macd_histogram": 0.8,
        "volume_ratio20": 1.1,
        "support": 120.0,
        "resistance": 135.0,
        "atr14": 3.0,
    })
    forecast = build_us_intraday_forecast(market, generated_at="fixed")
    news = {
        "status": "empty",
        "verification_status": "not_independently_verified",
        "latest_news_event_count": 0,
        "articles": [],
    }
    return market, forecast, news


def test_trade_plans_are_deterministic_ordered_and_distinguish_horizons():
    market, forecast, news = _inputs()
    context = {"avg_cost": 110, "quantity": 10, "available_cash": 10_000, "risk_budget": 250}
    first = build_us_trade_analysis(market, forecast, news, portfolio_context=context, generated_at="fixed")
    second = build_us_trade_analysis(market, forecast, news, portfolio_context=context, generated_at="fixed")
    assert first == second
    assert first["status"] == "available"
    assert set(first["horizons"]) == {"short", "swing", "long"}
    assert [first["horizons"][name]["window"] for name in ("short", "swing", "long")] == [60, 120, 252]
    for item in first["horizons"].values():
        low, high = item["entry_zone"]
        target_low, target_high = item["take_profit_zone"]
        assert 0 < item["stop_reference"] < low <= high < target_low <= target_high
        assert item["reward_risk_ratio"] > 0
        assert item["position_sizing"]["estimated_stop_risk"] <= 250
        assert item["position_sizing"]["estimated_capital_required"] <= 10_000
        assert item["holding_context"]["quantity"] == 10
    assert first["execution_enabled"] is False


def test_recent_unverified_direct_news_can_only_reduce_actionability():
    market, forecast, news = _inputs()
    for item in forecast["forecasts"].values():
        if item.get("status") == "available":
            item["high"]["quantiles"]["p50"] += 12
            item["high"]["quantiles"]["p75"] += 12
    baseline = build_us_trade_analysis(market, forecast, news, generated_at="fixed")
    news["status"] = "available"
    news["latest_news_event_count"] = 1
    gated = build_us_trade_analysis(market, forecast, news, generated_at="fixed")
    assert baseline["horizons"]["short"]["signal"] == "conditional_entry"
    assert gated["news_gate"]["actionability"] == "review_required"
    assert all(item["signal"] == "watch" for item in gated["horizons"].values())


@pytest.mark.parametrize("news", [None, {"status": "search_unavailable", "latest_news_event_count": 0}])
def test_missing_or_unavailable_news_withholds_signals(news):
    market, forecast, _ = _inputs()
    result = build_us_trade_analysis(market, forecast, news, generated_at="fixed")
    assert result["status"] == "available"
    assert all(item["signal"] == "withheld" for item in result["horizons"].values())


def test_unreliable_market_or_forecast_data_fails_closed():
    market, forecast, news = _inputs()
    bad_market = deepcopy(market)
    bad_market["price_basis"] = "provider_prices_unknown_volume_unknown"
    result = build_us_trade_analysis(bad_market, forecast, news, generated_at="fixed")
    assert result["status"] == "unavailable"
    assert result["reason"] == "market_adjustment_basis_unreliable"

    stale = deepcopy(market)
    stale["daily_indicators_date"] = "2020-01-01"
    result = build_us_trade_analysis(stale, forecast, news, generated_at="fixed")
    assert result["reason"] == "market_data_and_forecast_cutoff_mismatch"

    unavailable_forecast = deepcopy(forecast)
    unavailable_forecast["status"] = "unavailable"
    assert build_us_trade_analysis(market, unavailable_forecast, news, generated_at="fixed")["reason"] == "forecast_unavailable"


def test_position_sizing_requires_explicit_cash_and_risk_budget_and_rejects_bad_pct():
    market, forecast, news = _inputs()
    missing = build_us_trade_analysis(market, forecast, news, portfolio_context={"quantity": 5}, generated_at="fixed")
    assert missing["horizons"]["short"]["position_sizing"]["status"] == "unavailable"

    budgeted = build_us_trade_analysis(
        market, forecast, news,
        portfolio_context={"available_cash": 5_000, "risk_budget_pct": 0.02},
        generated_at="fixed",
    )
    sizing = budgeted["horizons"]["short"]["position_sizing"]
    assert sizing["status"] == "available"
    assert sizing["estimated_stop_risk"] <= 100

    invalid = build_us_trade_analysis(
        market, forecast, news,
        portfolio_context={"available_cash": 5_000, "risk_budget_pct": 2},
        generated_at="fixed",
    )
    assert "risk_budget_pct_must_be_between_zero_and_one" in invalid["portfolio_inputs"]["warnings"]
    assert invalid["horizons"]["short"]["position_sizing"]["status"] == "unavailable"
