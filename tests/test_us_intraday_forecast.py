import csv
import json
import math
from datetime import date
from types import SimpleNamespace

import exchange_calendars
import pytest

from src.analyzer import AnalysisResult, GeminiAnalyzer
from src.core.pipeline import StockAnalysisPipeline
from src.services.us_intraday_forecast import (
    WINDOWS,
    _prepare_daily_rows,
    build_us_intraday_forecast,
    forecast_report_lines,
    save_forecast_sidecars,
)


XNYS = exchange_calendars.get_calendar("XNYS")


def _market_data(*, count=520, split=False, split_ratio=2.0, adjustment="split_adjusted", code="NVDA"):
    sessions = XNYS.sessions_in_range("2024-01-02", "2026-12-11")[-count:]
    rows = []
    for index, stamp in enumerate(sessions):
        adjusted_close = 80 + index * 0.08 + math.sin(index / 9) * 2
        adjusted_open = adjusted_close - math.sin(index / 5) * 0.7
        adjusted_high = max(adjusted_open, adjusted_close) + 1.2 + (index % 5) * 0.08
        adjusted_low = min(adjusted_open, adjusted_close) - 1.0 - (index % 7) * 0.06
        raw_multiplier = split_ratio if split and index < len(sessions) // 2 else 1.0
        rows.append({
            "session_date": stamp.date().isoformat(),
            "open": adjusted_open * raw_multiplier,
            "high": adjusted_high * raw_multiplier,
            "low": adjusted_low * raw_multiplier,
            "close": adjusted_close * raw_multiplier,
            "split_ratio": split_ratio if split and index == len(sessions) // 2 else 0.0,
            "volume": 1_000_000 / raw_multiplier,
        })
    last = rows[-1]["session_date"]
    return {
        "code": code,
        "source": "yahoo_finance",
        "timezone": "America/New_York",
        "as_of": "2026-12-14T08:15:00-05:00",
        "forecast_date": "2026-12-14",
        "daily_indicators_date": last,
        "price_basis": f"provider_prices_{adjustment}_volume_{adjustment}",
        "indicators": {"volatility20_annualized": 0.31},
        "series": {"1d": {
            "price_adjustment": adjustment,
            "volume_adjustment": adjustment,
            "rows": rows,
        }},
    }


def test_fixed_windows_quantiles_intervals_and_probability_bounds_are_deterministic():
    data = _market_data()
    first = build_us_intraday_forecast(
        data,
        forecast_date="2026-12-14",
        target_prices=[100, 120, 500],
        generated_at="2026-12-14T13:00:00Z",
    )
    second = build_us_intraday_forecast(
        data,
        forecast_date="2026-12-14",
        target_prices=[100, 120, 500],
        generated_at="2026-12-14T13:00:00Z",
    )
    assert first == second
    assert first["status"] == "available" and first["primary_window"] == 252
    assert first["forecast_date"] == "2026-12-14"
    for window in WINDOWS:
        forecast = first["forecasts"][str(window)]
        assert forecast["sample_size"] == window
        for side in ("high", "low"):
            quantiles = list(forecast[side]["quantiles"].values())
            assert quantiles == sorted(quantiles)
            assert forecast[side]["interval_50"] == [quantiles[1], quantiles[3]]
            assert forecast[side]["interval_80"] == [quantiles[0], quantiles[4]]
        for probability in forecast["touch_probabilities"]:
            lower, upper = probability["confidence_interval_95"]
            assert 0 <= lower <= probability["probability"] <= upper <= 1
            assert probability["sample_size"] == window


def test_split_adjustment_produces_same_forecast_as_already_adjusted_history():
    adjusted = build_us_intraday_forecast(_market_data(split=False), generated_at="fixed")
    split = build_us_intraday_forecast(
        _market_data(split=True, adjustment="unadjusted"), generated_at="fixed",
    )
    assert split["previous_close"] == pytest.approx(adjusted["previous_close"])
    assert split["atr14"] == pytest.approx(adjusted["atr14"])
    assert split["forecasts"] == adjusted["forecasts"]
    assert "split_adjustment_applied" in split["warnings"]


def test_nvda_real_10_for_1_event_does_not_readjust_yahoo_split_adjusted_ohlcv():
    rows = [
        {"session_date": "2024-06-07", "open": 119.769996643066, "high": 121.692001342773,
         "low": 118.022003173828, "close": 120.888000488281, "volume": 412_386_000,
         "split_ratio": 0.0},
        {"session_date": "2024-06-10", "open": 120.370002746582, "high": 123.099998474121,
         "low": 117.01000213623, "close": 121.790000915527, "volume": 313_434_100,
         "split_ratio": 10.0},
    ]
    prepared, warnings = _prepare_daily_rows(
        rows, price_adjustment="split_adjusted", volume_adjustment="split_adjusted",
    )
    assert [row["close"] for row in prepared] == pytest.approx([120.888000488281, 121.790000915527])
    assert [row["volume"] for row in prepared] == pytest.approx([412_386_000, 313_434_100])
    assert all(row["adjustment_factor"] == 1 for row in prepared)
    assert "provider_split_adjusted_ohlcv_preserved" in warnings
    assert "split_adjustment_applied" not in warnings


def test_unadjusted_reverse_split_is_normalized_once():
    adjusted = build_us_intraday_forecast(_market_data(), generated_at="fixed")
    reverse_split = build_us_intraday_forecast(
        _market_data(split=True, split_ratio=0.1, adjustment="unadjusted"), generated_at="fixed",
    )
    assert reverse_split["status"] == "available"
    assert reverse_split["previous_close"] == pytest.approx(adjusted["previous_close"])
    assert reverse_split["atr14"] == pytest.approx(adjusted["atr14"])
    assert reverse_split["forecasts"] == adjusted["forecasts"]
    assert "split_adjustment_applied" in reverse_split["warnings"]


def test_unknown_or_mixed_ohlcv_adjustment_basis_fails_closed():
    unknown = build_us_intraday_forecast(
        _market_data(split=True, adjustment="unknown"), generated_at="fixed",
    )
    assert unknown["status"] == "unavailable"
    assert unknown["reason"] == "provider_ohlcv_adjustment_basis_unknown"
    assert "provider_ohlcv_adjustment_basis_unknown" in unknown["warnings"]

    mixed = _market_data()
    mixed["series"]["1d"]["price_adjustment"] = "split_adjusted"
    mixed["series"]["1d"]["volume_adjustment"] = "unadjusted"
    assert build_us_intraday_forecast(mixed, generated_at="fixed")["reason"] == (
        "provider_ohlcv_adjustment_basis_unknown"
    )


def test_dividend_adjusted_close_is_not_misused_as_a_split_factor():
    baseline = _market_data()
    dividend_adjusted = _market_data()
    for index, row in enumerate(dividend_adjusted["series"]["1d"]["rows"]):
        row["adj_close"] = row["close"] * (0.98 + index / 100_000)
    assert build_us_intraday_forecast(dividend_adjusted, generated_at="fixed")["forecasts"] == (
        build_us_intraday_forecast(baseline, generated_at="fixed")["forecasts"]
    )


def test_walk_forward_is_out_of_sample_and_reports_all_fixed_windows_and_baselines():
    forecast = build_us_intraday_forecast(_market_data(), generated_at="fixed")
    for window in WINDOWS:
        result = forecast["backtests"][str(window)]
        assert result["status"] == "available"
        assert result["leakage_check_passed"] is True
        assert result["sample_size"] >= 20
        assert set(result["baselines"]) == {"previous_close", "one_atr"}
        for side in ("high", "low"):
            assert result[side]["mae"] >= 0
            assert result[side]["rmse"] >= result[side]["mae"]
            assert result[side]["mape_pct"] >= 0
            assert set(result[side]["quantile_loss"]) == {"p10", "p25", "p50", "p75", "p90"}
            assert 0 <= result[side]["interval_50_coverage"] <= 1
            assert 0 <= result[side]["interval_80_coverage"] <= 1
        calibration = result["touch_probability_calibration"]
        assert 0 <= calibration["up_brier_score"] <= 1
        assert 0 <= calibration["down_brier_score"] <= 1
    assert all(row["training_end"] < row["forecast_date"] for row in forecast["backtest_rows"])


def test_insufficient_or_stale_data_never_fabricates_forecast_or_accuracy():
    undated_data = _market_data()
    undated_data.pop("forecast_date")
    undated = build_us_intraday_forecast(undated_data, generated_at="fixed")
    assert undated["status"] == "unavailable" and undated["reason"] == "forecast_session_unverified"

    insufficient = build_us_intraday_forecast(_market_data(count=50), generated_at="fixed")
    assert insufficient["status"] == "unavailable"
    assert insufficient["reason"] == "insufficient_training_samples"
    assert all(item["status"] == "unavailable" for item in insufficient["forecasts"].values())
    assert all(item["status"] == "unavailable" for item in insufficient["backtests"].values())

    stale_data = _market_data()
    stale_data["daily_indicators_date"] = "2020-01-01"
    stale = build_us_intraday_forecast(stale_data, generated_at="fixed")
    assert stale["status"] == "unavailable"
    assert stale["reason"] == "daily_data_missing_stale_or_not_cut_off"

    abnormal_data = _market_data()
    abnormal_data["series"]["1d"]["rows"][250]["open"] *= 2
    abnormal_data["series"]["1d"]["rows"][250]["high"] *= 2
    abnormal_data["series"]["1d"]["rows"][250]["low"] *= 2
    abnormal_data["series"]["1d"]["rows"][250]["close"] *= 2
    abnormal_data["series"]["1d"]["rows"][250]["adj_close"] = None
    abnormal = build_us_intraday_forecast(abnormal_data, generated_at="fixed")
    assert abnormal["status"] == "unavailable"
    assert abnormal["reason"] == "possible_unadjusted_corporate_action_or_abnormal_price_jump"


def test_premarket_is_disclosed_but_not_used_without_matching_point_in_time_history():
    baseline = build_us_intraday_forecast(_market_data(), generated_at="fixed")
    premarket = build_us_intraday_forecast(_market_data(), generated_at="fixed", premarket_price=123.45)
    assert premarket["premarket"] == {
        "price": 123.45,
        "used": False,
        "reason": "matching_point_in_time_history_unavailable",
        "historical_sample_size": 0,
    }
    assert premarket["forecasts"] == baseline["forecasts"]
    assert "premarket_quote_disclosed_but_not_used_without_matching_historical_snapshots" in premarket["limitations"]


def test_exchange_sessions_and_sidecars_and_report_output(tmp_path):
    data = _market_data(code="AAPL")
    forecast = build_us_intraday_forecast(data, forecast_date="2026-12-14", generated_at="fixed")
    assert all(XNYS.is_session(row["session_date"]) for row in data["series"]["1d"]["rows"])
    result = SimpleNamespace(us_price_forecast=forecast)
    report = tmp_path / "report.md"
    report.write_text("# report", encoding="utf-8")
    save_forecast_sidecars(str(report), [result])

    payload = json.loads((tmp_path / "report.forecast.json").read_text(encoding="utf-8"))
    assert payload["stocks"][0]["code"] == "AAPL"
    assert "backtest_rows" not in payload["stocks"][0]
    with (tmp_path / "report.forecast_backtest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and {row["window"] for row in rows} == {"60", "120", "252"}
    assert all(row["training_end"] < row["forecast_date"] for row in rows)

    markdown = "\n".join(forecast_report_lines(forecast, "zh"))
    assert "美股日内价格预测" in markdown
    assert "P10" in markdown and "滚动样本外回测" in markdown
    assert "yahoo_finance" in markdown and "盘前条件预测" in markdown


def test_us_turnover_uses_usd_in_prompt_and_market_snapshot():
    analyzer = GeminiAnalyzer.__new__(GeminiAnalyzer)
    assert analyzer._format_amount(250_000_000, currency="USD") == "2.50 亿美元"
    snapshot = analyzer._build_market_snapshot({
        "code": "TSLA",
        "date": "2026-12-14",
        "today": {"open": 100, "high": 105, "low": 98, "close": 103, "amount": 250_000_000},
        "yesterday": {"close": 100},
        "realtime": {"currency": "USD"},
    })
    assert snapshot["amount"] == "2.50 亿美元"
    assert "人民币" not in snapshot["amount"] and "亿元" not in snapshot["amount"]


def test_pipeline_attaches_forecast_and_moves_postmarket_or_holiday_to_next_session(monkeypatch):
    market = _market_data(code="TSLA")
    quality = {
        "status": "fallback", "provider": "yahoo_finance", "price": None,
        "currency": "USD", "market_phase": "daily_reference",
        "reported_delay_minutes": None, "observed_age_seconds": None,
        "provider_timestamp": None, "trade_levels_status": "withheld",
    }
    market["quote"] = quality
    result = AnalysisResult(
        code="TSLA", name="Tesla", sentiment_score=50, trend_prediction="震荡",
        operation_advice="观望", dashboard={}, news_evidence={},
    )
    context = {"us_quote_quality": quality, "today": {}, "trend_analysis": {}, "trend_result": {}}
    phase = {
        "phase": "postmarket", "session_date": "2026-12-18", "is_trading_day": True,
        "market_local_time": "2026-12-18T17:00:00-05:00",
    }
    monkeypatch.setattr("src.core.pipeline.get_next_trading_date", lambda market_name, day: date(2026, 12, 21))
    monkeypatch.setattr("src.core.pipeline.get_trading_dates", lambda *args: ())
    StockAnalysisPipeline._apply_us_report_checks(result, context, phase, market)
    assert result.us_price_forecast["forecast_date"] == "2026-12-21"
    assert result.us_price_forecast["status"] == "available"
    assert result.us_price_forecast["quote_quality"]["status"] == "fallback"
    assert result.us_trade_analysis["status"] == "unavailable"
    assert result.us_trade_analysis["reason"] == "required_technical_indicators_missing"
    assert result.us_trade_analysis["strategy_backtest"]["execution_enabled"] is False
