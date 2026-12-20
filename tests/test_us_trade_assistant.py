import csv
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.services.us_trade_assistant import (
    build_us_trade_analysis,
    build_us_trade_backtest,
    save_trade_sidecars,
    trade_report_lines,
)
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
        assert item["order_type"] == "buy_limit"
        assert item["entry_limit_price"] == item["entry_zone"][1]
        assert item["target_probability_interpretation"] == "historical_price_touch_probability_not_profit_probability"
        assert len(item["target_touch_probabilities"]) == 2
        assert all(probability["status"] == "available" for probability in item["target_touch_probabilities"])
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


def test_trade_backtest_is_walk_forward_and_reports_costs_fills_and_baselines():
    market, _, _ = _inputs()
    result = build_us_trade_backtest(market)
    short = result["horizons"]["short"]
    assert result["status"] == "available"
    assert short["trade_count"] > 0
    assert short["unfilled_count"] > 0
    assert short["walk_forward_evaluation_count"] > short["qualifying_signal_count"]
    assert short["qualifying_signal_count"] == short["trade_count"] + short["unfilled_count"]
    assert short["rule_rejected_count"] > 0
    assert short["leakage_check_passed"] is True
    assert 0 <= short["win_rate"] <= 1
    assert short["max_drawdown_pct"] >= 0
    assert short["holding_period_max_drawdown_pct"] >= 0
    assert short["daily_equity_curve"]
    assert short["sharpe_ratio_annualized"] is not None
    assert short["sample_assessment"]["strategy_reliability"] == "not_established"
    assert short["trade_result_uncertainty"]["win_rate_confidence_interval_95"][0] <= short["win_rate"]
    assert short["trade_result_uncertainty"]["win_rate_confidence_interval_95"][1] >= short["win_rate"]
    assert short["baselines"]["cash_return_pct"] == 0
    assert short["baselines"]["buy_and_hold_net_return_pct"] is not None
    assert all(row["training_end"] < row["signal_date"] for row in result["rows"])
    assert any(row["exit_reason"] == "gap_above_entry_zone" for row in result["rows"])
    filled = [row for row in result["rows"] if row["fill_status"] == "filled"]
    assert all(row["commission_cost"] > 0 for row in filled)
    assert all(row["entry_price"] <= row["entry_limit_price"] for row in filled)
    assert all(row["liquidity_reference_end_date"] < row["entry_date"] for row in filled)
    assert all(row["liquidity_reference_source"] == "median_completed_daily_volume_before_order_date" for row in filled)


def test_position_size_never_uses_order_day_complete_volume():
    market, _, _ = _inputs()
    baseline = build_us_trade_backtest(market)
    first = next(row for row in baseline["rows"] if row["fill_status"] == "filled")
    changed = deepcopy(market)
    order_day = next(
        row for row in changed["series"]["1d"]["rows"]
        if row["session_date"] == first["entry_date"]
    )
    order_day["volume"] *= 10_000
    rerun = build_us_trade_backtest(changed)
    observation = next(
        row for row in rerun["rows"]
        if row.get("entry_date") == first["entry_date"] and row["horizon"] == first["horizon"]
    )
    assert observation["quantity"] == first["quantity"]
    assert observation["liquidity_reference_volume"] == first["liquidity_reference_volume"]


def test_buy_limit_slippage_is_capped_at_entry_high():
    market, _, _ = _inputs()
    result = build_us_trade_backtest(market, assumptions={"slippage_bps_per_side": 500})
    filled = [row for row in result["rows"] if row["fill_status"] == "filled"]
    assert filled
    assert any(row["entry_price"] == pytest.approx(row["entry_limit_price"]) for row in filled)
    assert all(row["entry_price"] <= row["entry_limit_price"] for row in filled)


def test_daily_mark_to_market_captures_open_position_drawdown_and_sample_warning():
    market, _, _ = _inputs()
    result = build_us_trade_backtest(market)
    short = result["horizons"]["short"]
    assert len(short["daily_equity_curve"]) > short["trade_count"]
    assert short["max_drawdown_pct"] >= short["closed_trade_only_max_drawdown_pct"]
    assert short["sample_assessment"]["status"] == "insufficient"
    assert short["sample_assessment"]["minimum_for_basic_inference"] == 30
    assert short["sample_assessment"]["minimum_for_reliability_review"] == 100


def test_transaction_costs_reduce_strategy_result_without_changing_historical_inputs():
    market, _, _ = _inputs()
    no_cost = build_us_trade_backtest(
        market, assumptions={"commission_bps_per_side": 0, "slippage_bps_per_side": 0}
    )
    with_cost = build_us_trade_backtest(market)
    assert with_cost["horizons"]["short"]["net_return_pct"] < no_cost["horizons"]["short"]["net_return_pct"]
    assert with_cost["horizons"]["short"]["trade_count"] == no_cost["horizons"]["short"]["trade_count"]


def test_same_bar_stop_and_target_uses_conservative_stop_ordering():
    market, _, _ = _inputs()
    baseline = build_us_trade_backtest(market)
    first = next(row for row in baseline["rows"] if row["fill_status"] == "filled")
    changed = deepcopy(market)
    bar = next(row for row in changed["series"]["1d"]["rows"] if row["session_date"] == first["entry_date"])
    bar["low"] = min(bar["low"], first["stop_reference"] * 0.99)
    bar["high"] = max(bar["high"], first["target_reference"] * 1.01)
    result = build_us_trade_backtest(changed)
    observation = next(
        row for row in result["rows"]
        if row.get("entry_date") == first["entry_date"] and row["horizon"] == first["horizon"]
    )
    assert observation["exit_reason"] == "stop_before_target_when_intraday_sequence_unknown"
    assert observation["net_pnl"] < 0


def test_trade_backtest_fails_closed_for_bad_basis_and_invalid_assumptions():
    market, _, _ = _inputs()
    market["price_basis"] = "unknown"
    assert build_us_trade_backtest(market)["reason"] == "market_adjustment_basis_unreliable"
    market, _, _ = _inputs()
    result = build_us_trade_backtest(market, assumptions={"max_volume_participation": 0})
    assert result["reason"] == "invalid_backtest_assumptions"


def test_trade_report_and_structured_sidecars(tmp_path):
    market, forecast, news = _inputs()
    analysis = build_us_trade_analysis(
        market, forecast, news,
        portfolio_context={"available_cash": 10_000, "risk_budget": 200},
        generated_at="fixed",
    )
    analysis["strategy_backtest"] = build_us_trade_backtest(market)
    report = tmp_path / "report.md"
    report.write_text("# report", encoding="utf-8")
    save_trade_sidecars(str(report), [SimpleNamespace(us_trade_analysis=analysis)])

    payload = json.loads((tmp_path / "report.trade.json").read_text(encoding="utf-8"))
    assert payload["stocks"][0]["code"] == market["code"]
    assert "rows" not in payload["stocks"][0]["strategy_backtest"]
    with (tmp_path / "report.trade_backtest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and {row["horizon"] for row in rows} >= {"short"}
    assert all(row["training_end"] < row["signal_date"] for row in rows)

    chinese = "\n".join(trade_report_lines(analysis, "zh"))
    english = "\n".join(trade_report_lines(analysis, "en"))
    assert "美股买卖辅助分析" in chinese and "样本外交易策略回测" in chinese
    assert "US trade decision support" in english and "Execution / broker integration" in english
    assert "False / False" in english
