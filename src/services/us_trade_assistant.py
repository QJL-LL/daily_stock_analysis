"""Deterministic US trade-planning helpers built on audited V1.3 inputs.

The module produces conditional reference levels, never orders.  LLM output is
not an input.  Unverified news can only reduce actionability; it cannot create
or strengthen a trade signal.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from src.services.us_intraday_forecast import (
    _causal_atr14,
    _distribution,
    _prepare_daily_rows,
    _samples,
    _touch_probability,
    _wilson,
    _write_atomic,
)
from src.services.us_quant import _indicators


MODEL_VERSION = "us_trade_assistant_v1_4_1"
MINIMUM_TRADES_FOR_BASIC_INFERENCE = 30
MINIMUM_TRADES_FOR_RELIABILITY_REVIEW = 100
HORIZONS = {
    "short": {"window": 60, "minimum_reward_risk": 1.5, "max_holding_sessions": 3},
    "swing": {"window": 120, "minimum_reward_risk": 2.0, "max_holding_sessions": 20},
    "long": {"window": 252, "minimum_reward_risk": 2.5, "max_holding_sessions": 126},
}
BACKTEST_ASSUMPTIONS = {
    "starting_cash": 100_000.0,
    "risk_budget_pct": 0.01,
    "max_position_pct": 0.25,
    "commission_bps_per_side": 5.0,
    "slippage_bps_per_side": 5.0,
    "max_volume_participation": 0.01,
}


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive(value: Any, *, allow_zero: bool = False) -> Optional[float]:
    number = _finite(value)
    if number is None or number < 0 or (not allow_zero and number == 0):
        return None
    return number


def _portfolio_inputs(value: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    raw = value if isinstance(value, Mapping) else {}
    quantity = _positive(raw.get("quantity"), allow_zero=True)
    cost_basis = _positive(raw.get("cost_basis")) or _positive(raw.get("avg_cost"))
    available_cash = _positive(raw.get("available_cash"), allow_zero=True)
    risk_amount = _positive(raw.get("risk_budget_amount")) or _positive(raw.get("risk_budget"))
    risk_pct = _finite(raw.get("risk_budget_pct"))
    warnings = []
    if risk_pct is not None and not 0 < risk_pct <= 1:
        warnings.append("risk_budget_pct_must_be_between_zero_and_one")
        risk_pct = None
    percentage_amount = available_cash * risk_pct if available_cash is not None and risk_pct is not None else None
    if risk_amount is not None and percentage_amount is not None:
        effective_risk = min(risk_amount, percentage_amount)
    else:
        effective_risk = risk_amount if risk_amount is not None else percentage_amount
    return {
        "cost_basis": cost_basis,
        "quantity": quantity,
        "available_cash": available_cash,
        "risk_budget_amount": effective_risk,
        "risk_budget_pct": risk_pct,
        "warnings": warnings,
    }


def _news_gate(evidence: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not isinstance(evidence, Mapping):
        return {
            "status": "unavailable",
            "reason": "news_evidence_missing",
            "latest_direct_event_count": 0,
            "actionability": "withheld",
        }
    status = str(evidence.get("status") or "unknown")
    latest = int(_positive(evidence.get("latest_news_event_count"), allow_zero=True) or 0)
    if status == "search_unavailable":
        actionability, reason = "withheld", "news_search_unavailable"
    elif status not in {"available", "empty"}:
        actionability, reason = "withheld", "news_evidence_status_unreliable"
    elif latest > 0:
        actionability, reason = "review_required", "recent_direct_news_requires_source_review"
    else:
        actionability, reason = "eligible", None
    return {
        "status": status,
        "verification_status": evidence.get("verification_status"),
        "latest_direct_event_count": latest,
        "actionability": actionability,
        "reason": reason,
        "rule": "unverified_news_may_only_withhold_or_reduce_actionability",
    }


def _technical_score(indicators: Mapping[str, Any], baseline: float) -> Dict[str, Any]:
    ma20 = _finite(indicators.get("ma20"))
    ma60 = _finite(indicators.get("ma60"))
    rsi = _finite(indicators.get("rsi14"))
    macd_histogram = _finite(indicators.get("macd_histogram"))
    volume_ratio = _finite(indicators.get("volume_ratio20"))
    if None in {ma20, ma60, rsi, macd_histogram}:
        return {"status": "unavailable", "reason": "required_technical_indicators_missing"}
    checks = {
        "close_above_ma20": baseline > ma20,
        "ma20_above_ma60": ma20 > ma60,
        "macd_histogram_positive": macd_histogram > 0,
        "rsi_in_constructive_range": 40 <= rsi <= 70,
        "volume_not_abnormally_thin": volume_ratio is not None and volume_ratio >= 0.8,
    }
    score = sum(float(value) for value in checks.values())
    if rsi >= 75:
        score -= 1.0
    if volume_ratio is not None and volume_ratio >= 2.5:
        score -= 0.5
    return {
        "status": "available",
        "score": max(0.0, score),
        "maximum_score": 5.0,
        "checks": checks,
        "values": {
            "ma20": ma20, "ma60": ma60, "rsi14": rsi,
            "macd_histogram": macd_histogram, "volume_ratio20": volume_ratio,
        },
    }


def _position_plan(inputs: Mapping[str, Any], entry_price: float, stop_price: float) -> Dict[str, Any]:
    risk_per_share = entry_price - stop_price
    cash = inputs.get("available_cash")
    risk_budget = inputs.get("risk_budget_amount")
    result = {
        "inputs": dict(inputs),
        "risk_per_share": risk_per_share if risk_per_share > 0 else None,
        "status": "unavailable",
        "reason": "available_cash_and_risk_budget_required",
        "recommended_additional_quantity": None,
    }
    if risk_per_share <= 0:
        result["reason"] = "invalid_entry_stop_relationship"
        return result
    if cash is None or risk_budget is None:
        return result
    by_cash = math.floor(cash / entry_price)
    by_risk = math.floor(risk_budget / risk_per_share)
    quantity = max(0, min(by_cash, by_risk))
    result.update({
        "status": "available",
        "reason": None,
        "max_quantity_by_cash": by_cash,
        "max_quantity_by_risk": by_risk,
        "recommended_additional_quantity": quantity,
        "estimated_capital_required": quantity * entry_price,
        "estimated_stop_risk": quantity * risk_per_share,
        "whole_share_conservative_sizing": True,
    })
    return result


def _reference_levels(
    profile: Mapping[str, Any],
    distribution: Mapping[str, Any],
    baseline: float,
    atr: float,
    indicators: Mapping[str, Any],
) -> Dict[str, Any]:
    """Derive the same auditable price levels for live plans and backtests."""
    low = distribution["low"]["quantiles"]
    high = distribution["high"]["quantiles"]
    support = _finite(indicators.get("support"))
    resistance = _finite(indicators.get("resistance"))
    lower_candidates = [float(low["p25"])]
    if support is not None and support < baseline:
        lower_candidates.append(support)
    entry_low = max(lower_candidates)
    entry_high = min(baseline, max(float(low["p50"]), entry_low + 0.25 * atr))
    stop_candidates = [float(low["p10"]), entry_low - 0.5 * atr]
    if support is not None and support < entry_low:
        stop_candidates.append(support - 0.25 * atr)
    stop = min(stop_candidates)
    target_low = max(float(high["p50"]), entry_high + atr)
    target_high = float(high["p75"])
    if resistance is not None and resistance > entry_high:
        target_high = max(target_high, resistance)
    target_high = max(target_high, target_low)
    midpoint = (entry_low + entry_high) / 2
    risk = midpoint - stop
    reward = target_low - midpoint
    if not (0 < stop < entry_low <= entry_high < target_low <= target_high and risk > 0):
        return {"status": "unavailable", "reason": "invalid_level_relationship"}
    return {
        "status": "available",
        "entry_low": entry_low,
        "entry_high": entry_high,
        "midpoint": midpoint,
        "stop": stop,
        "target_low": target_low,
        "target_high": target_high,
        "reward_risk_ratio": reward / risk,
        "minimum_reward_risk": float(profile["minimum_reward_risk"]),
    }


def _horizon_plan(
    name: str,
    profile: Mapping[str, Any],
    forecast: Mapping[str, Any],
    indicators: Mapping[str, Any],
    technical: Mapping[str, Any],
    news: Mapping[str, Any],
    portfolio: Mapping[str, Any],
    probability_samples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    window = int(profile["window"])
    distribution = (forecast.get("forecasts") or {}).get(str(window)) or {}
    if distribution.get("status") != "available":
        return {
            "status": "unavailable", "horizon": name, "window": window,
            "reason": distribution.get("reason") or "forecast_window_unavailable",
        }
    baseline = float(forecast["previous_close"])
    atr = float(forecast["atr14"])
    levels = _reference_levels(profile, distribution, baseline, atr, indicators)
    if levels["status"] != "available":
        return {"status": "unavailable", "horizon": name, "window": window, "reason": "invalid_level_relationship"}
    entry_low, entry_high = levels["entry_low"], levels["entry_high"]
    stop = levels["stop"]
    target_low, target_high = levels["target_low"], levels["target_high"]
    midpoint = levels["midpoint"]
    reward_risk = levels["reward_risk_ratio"]
    minimum_rr = levels["minimum_reward_risk"]
    technical_score = float(technical["score"])
    if news["actionability"] == "withheld":
        signal, actionability = "withheld", "withheld"
    elif news["actionability"] == "review_required":
        signal, actionability = "watch", "review_required"
    elif technical_score >= 3.0 and reward_risk >= minimum_rr:
        signal, actionability = "conditional_entry", "conditional"
    elif technical_score <= 1.0:
        signal, actionability = "risk_control", "conditional"
    else:
        signal, actionability = "watch", "conditional"
    position = _position_plan(portfolio, midpoint, stop)
    target_probabilities = []
    for label, target in (("target_low", target_low), ("target_high", target_high)):
        if probability_samples:
            probability = _touch_probability(probability_samples, baseline, atr, target)
            probability.update({"target_label": label, "status": "available"})
        else:
            probability = {
                "target_label": label,
                "target_price": target,
                "status": "unavailable",
                "reason": "matching_historical_probability_samples_unavailable",
            }
        target_probabilities.append(probability)
    holding_quantity = portfolio.get("quantity")
    cost_basis = portfolio.get("cost_basis")
    return {
        "status": "available",
        "horizon": name,
        "window": window,
        "max_holding_sessions": profile["max_holding_sessions"],
        "signal": signal,
        "actionability": actionability,
        "technical_score": technical_score,
        "minimum_reward_risk": minimum_rr,
        "entry_zone": [entry_low, entry_high],
        "order_type": "buy_limit",
        "entry_rule": "buy_limit_at_entry_high_or_better_after_price_enters_zone; no_market_chasing",
        "entry_limit_price": entry_high,
        "stop_reference": stop,
        "take_profit_zone": [target_low, target_high],
        "reward_risk_ratio": reward_risk,
        "target_touch_probabilities": target_probabilities,
        "target_probability_interpretation": "historical_price_touch_probability_not_profit_probability",
        "position_sizing": position,
        "holding_context": {
            "quantity": holding_quantity,
            "cost_basis": cost_basis,
            "reference_unrealized_pct": (
                (baseline / cost_basis - 1) * 100
                if cost_basis is not None and holding_quantity is not None and holding_quantity > 0 else None
            ),
        },
        "invalidation_conditions": [
            f"completed_close_below_{stop:.6f}",
            "forecast_session_expired",
            "gap_opens_below_stop_or_above_entry_zone",
            "new_material_event_not_independently_verified",
            "market_data_or_adjustment_basis_becomes_unreliable",
        ],
        "limitations": [
            "levels_are_conditional_references_not_orders",
            "intraday_ohlc_cannot_prove_execution_sequence",
            "news_is_not_used_as_confirmed_directional_evidence",
            "target_touch_probability_is_not_trade_profit_probability",
        ],
    }


def _probability_samples_by_window(
    market_data: Mapping[str, Any], forecast: Mapping[str, Any],
) -> Dict[int, Sequence[Mapping[str, Any]]]:
    series = ((market_data or {}).get("series") or {}).get("1d") or {}
    rows, _warnings = _prepare_daily_rows(
        series.get("rows") or (),
        price_adjustment=str(series.get("price_adjustment") or "unknown"),
        volume_adjustment=str(series.get("volume_adjustment") or "unknown"),
    )
    if not rows or rows[-1]["session_date"] != forecast.get("previous_session_date"):
        return {}
    samples = _samples(rows, _causal_atr14(rows))
    return {
        int(profile["window"]): samples[-int(profile["window"]):]
        for profile in HORIZONS.values()
        if len(samples) >= int(profile["window"])
    }


def build_us_trade_analysis(
    market_data: Mapping[str, Any],
    forecast: Mapping[str, Any],
    news_evidence: Optional[Mapping[str, Any]],
    *,
    portfolio_context: Optional[Mapping[str, Any]] = None,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build deterministic, conditional US trade-assistance plans."""
    generated_at = generated_at or datetime.now(timezone.utc).isoformat()
    base = {
        "schema_version": 1,
        "model_version": MODEL_VERSION,
        "code": forecast.get("code") or market_data.get("code"),
        "forecast_date": forecast.get("forecast_date"),
        "generated_at": generated_at,
        "currency": "USD",
        "status": "unavailable",
        "reason": None,
        "execution_enabled": False,
        "broker_integration": False,
    }
    if forecast.get("status") != "available":
        return {**base, "reason": "forecast_unavailable", "horizons": {}}
    if market_data.get("daily_indicators_date") != forecast.get("previous_session_date"):
        return {**base, "reason": "market_data_and_forecast_cutoff_mismatch", "horizons": {}}
    if market_data.get("price_basis") != "provider_prices_split_adjusted_volume_split_adjusted":
        return {**base, "reason": "market_adjustment_basis_unreliable", "horizons": {}}
    indicators = market_data.get("indicators") or {}
    technical = _technical_score(indicators, float(forecast["previous_close"]))
    if technical.get("status") != "available":
        return {**base, "reason": technical.get("reason"), "horizons": {}}
    news = _news_gate(news_evidence)
    portfolio = _portfolio_inputs(portfolio_context)
    probability_samples = _probability_samples_by_window(market_data, forecast)
    horizons = {
        name: _horizon_plan(
            name, profile, forecast, indicators, technical, news, portfolio,
            probability_samples.get(int(profile["window"]), ()),
        )
        for name, profile in HORIZONS.items()
    }
    if not any(item.get("status") == "available" for item in horizons.values()):
        return {**base, "reason": "all_horizons_unavailable", "horizons": horizons}
    return {
        **base,
        "status": "available",
        "reason": None,
        "data_cutoff": forecast.get("previous_session_date"),
        "reference_price": forecast.get("previous_close"),
        "atr14": forecast.get("atr14"),
        "price_basis": market_data.get("price_basis"),
        "data_quality": {
            "daily_bar_cutoff": market_data.get("daily_indicators_date"),
            "forecast_training_cutoff": forecast.get("previous_session_date"),
            "market_data_as_of": forecast.get("market_data_as_of"),
            "source": forecast.get("source") or market_data.get("source"),
            "daily_data_status": "current_for_forecast_cutoff",
            "quote_status": (forecast.get("quote_quality") or {}).get("status"),
        },
        "technical": technical,
        "news_gate": news,
        "portfolio_inputs": portfolio,
        "horizons": horizons,
        "disclaimer": "decision_support_only_not_investment_advice_or_trade_execution",
    }


def _indicator_snapshots(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    frame = pd.DataFrame(rows)
    computed = _indicators(frame)
    snapshots: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        values = {
            key: _finite(computed.iloc[index].get(key))
            for key in ("ma20", "ma60", "rsi14", "macd_histogram", "volume_ratio20")
        }
        recent = frame.iloc[max(0, index - 19):index + 1]
        reference = float(row["close"])
        lows = recent.loc[recent["low"] < reference, "low"]
        highs = recent.loc[recent["high"] > reference, "high"]
        values["support"] = float(lows.max()) if len(recent) == 20 and not lows.empty else None
        values["resistance"] = float(highs.min()) if len(recent) == 20 and not highs.empty else None
        snapshots.append(values)
    return snapshots


def _max_drawdown(equity_curve: Sequence[float]) -> float:
    peak = equity_curve[0]
    drawdown = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        drawdown = max(drawdown, (peak - value) / peak if peak else 0.0)
    return drawdown


def _historical_volume_reference(
    rows: Sequence[Mapping[str, Any]], index: int, lookback: int = 20,
) -> tuple[Optional[float], int]:
    known = [
        float(item["volume"])
        for item in rows[max(0, index - lookback):index]
        if _positive(item.get("volume")) is not None
    ]
    if not known:
        return None, 0
    known.sort()
    middle = len(known) // 2
    median = known[middle] if len(known) % 2 else (known[middle - 1] + known[middle]) / 2
    return median, len(known)


def _daily_equity_curve(
    rows: Sequence[Mapping[str, Any]],
    first_index: Optional[int],
    starting_cash: float,
    filled: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    if first_index is None:
        return []
    by_entry = {int(item["entry_row_index"]): item for item in filled}
    active: Optional[Mapping[str, Any]] = None
    realized_equity = starting_cash
    curve: List[Dict[str, Any]] = [{
        "session_date": rows[max(0, first_index - 1)]["session_date"],
        "equity": starting_cash,
        "position_open": False,
    }]
    for index in range(first_index, len(rows)):
        if index in by_entry:
            active = by_entry[index]
        if active is None:
            marked = realized_equity
        elif index >= int(active["exit_row_index"]):
            realized_equity = float(active["equity_before_entry"]) + float(active["net_pnl"])
            marked = realized_equity
            active = None
        else:
            marked = (
                float(active["equity_before_entry"])
                - float(active["entry_commission"])
                + float(active["quantity"])
                * (float(rows[index]["close"]) - float(active["entry_price"]))
            )
        curve.append({
            "session_date": rows[index]["session_date"],
            "equity": marked,
            "position_open": active is not None,
        })
    return curve


def _annualized_sharpe(equity_curve: Sequence[Mapping[str, Any]]) -> tuple[Optional[float], Optional[str]]:
    returns = []
    for previous, current in zip(equity_curve, equity_curve[1:]):
        prior = float(previous["equity"])
        if prior > 0:
            returns.append(float(current["equity"]) / prior - 1)
    if len(returns) < 2:
        return None, "insufficient_daily_returns"
    mean = sum(returns) / len(returns)
    variance = sum((value - mean) ** 2 for value in returns) / (len(returns) - 1)
    if variance <= 0:
        return None, "zero_daily_return_variance"
    return mean / math.sqrt(variance) * math.sqrt(252), None


def _sample_assessment(trade_count: int) -> Dict[str, Any]:
    if trade_count < MINIMUM_TRADES_FOR_BASIC_INFERENCE:
        status = "insufficient"
    elif trade_count < MINIMUM_TRADES_FOR_RELIABILITY_REVIEW:
        status = "limited_not_reliable"
    else:
        status = "adequate_for_estimation_not_proof"
    return {
        "status": status,
        "trade_count": trade_count,
        "minimum_for_basic_inference": MINIMUM_TRADES_FOR_BASIC_INFERENCE,
        "minimum_for_reliability_review": MINIMUM_TRADES_FOR_RELIABILITY_REVIEW,
        "strategy_reliability": "not_established",
        "warning": "historical_trade_sample_does_not_establish_future_strategy_reliability",
    }


def _trade_uncertainty(filled: Sequence[Mapping[str, Any]], wins: int) -> Dict[str, Any]:
    count = len(filled)
    lower, upper = _wilson(wins, count)
    position_returns = [float(item["net_return_on_position_pct"]) for item in filled]
    if count > 1:
        mean = sum(position_returns) / count
        variance = sum((value - mean) ** 2 for value in position_returns) / (count - 1)
        margin = 1.959963984540054 * math.sqrt(variance / count)
        mean_interval = [mean - margin, mean + margin]
    else:
        mean_interval = None
    return {
        "win_rate_confidence_interval_95": [lower, upper],
        "mean_position_return_confidence_interval_95_pct": mean_interval,
        "method": "wilson_win_rate_and_normal_mean_interval",
        "limitations": [
            "small_and_non_independent_trade_samples_can_make_intervals_unstable",
            "historical_uncertainty_does_not_bound_future_outcomes",
        ],
    }


def _strategy_window(
    rows: Sequence[Mapping[str, Any]],
    atr: Sequence[Optional[float]],
    sample_rows: Sequence[Mapping[str, Any]],
    snapshots: Sequence[Mapping[str, Any]],
    name: str,
    profile: Mapping[str, Any],
    assumptions: Mapping[str, float],
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    window = int(profile["window"])
    prior_by_index = {int(item["row_index"]): position for position, item in enumerate(sample_rows)}
    commission = assumptions["commission_bps_per_side"] / 10_000
    slippage = assumptions["slippage_bps_per_side"] / 10_000
    starting_cash = assumptions["starting_cash"]
    equity = starting_cash
    equity_curve = [equity]
    records: List[Dict[str, Any]] = []
    evaluation_count = 0
    rule_rejected_count = 0
    first_evaluation_index: Optional[int] = None
    index = 1
    while index < len(rows):
        position = prior_by_index.get(index)
        if position is None or position < window or atr[index - 1] is None:
            index += 1
            continue
        first_evaluation_index = first_evaluation_index or index
        training = sample_rows[position - window:position]
        baseline, prior_atr = float(rows[index - 1]["close"]), float(atr[index - 1])
        distribution = _distribution(training, baseline, prior_atr)
        technical = _technical_score(snapshots[index - 1], baseline)
        levels = _reference_levels(profile, distribution, baseline, prior_atr, snapshots[index - 1])
        common = {
            "horizon": name,
            "window": window,
            "signal_date": rows[index]["session_date"],
            "training_start": training[0]["session_date"],
            "training_end": training[-1]["session_date"],
            "previous_close": baseline,
            "atr14": prior_atr,
        }
        if technical.get("status") != "available" or levels.get("status") != "available":
            index += 1
            continue
        evaluation_count += 1
        common.update({
            "entry_low": levels["entry_low"], "entry_high": levels["entry_high"],
            "stop_reference": levels["stop"], "target_reference": levels["target_low"],
            "reward_risk_ratio": levels["reward_risk_ratio"], "technical_score": technical["score"],
        })
        if technical["score"] < 3 or levels["reward_risk_ratio"] < levels["minimum_reward_risk"]:
            rule_rejected_count += 1
            index += 1
            continue
        day = rows[index]
        if day["open"] < levels["stop"]:
            records.append({**common, "fill_status": "not_filled", "exit_reason": "gap_below_stop"})
            index += 1
            continue
        if day["open"] > levels["entry_high"]:
            records.append({**common, "fill_status": "not_filled", "exit_reason": "gap_above_entry_zone"})
            index += 1
            continue
        if day["high"] < levels["entry_low"] or day["low"] > levels["entry_high"]:
            records.append({**common, "fill_status": "not_filled", "exit_reason": "entry_zone_not_touched"})
            index += 1
            continue
        reference_entry = max(float(day["open"]), levels["entry_low"])
        entry_limit = levels["entry_high"]
        entry_price = min(reference_entry * (1 + slippage), entry_limit)
        risk_per_share = entry_price - levels["stop"]
        max_by_risk = math.floor(equity * assumptions["risk_budget_pct"] / risk_per_share) if risk_per_share > 0 else 0
        max_by_capital = math.floor(equity * assumptions["max_position_pct"] / entry_price)
        known_volume, volume_lookback = _historical_volume_reference(rows, index)
        max_by_volume = (
            math.floor(known_volume * assumptions["max_volume_participation"])
            if known_volume is not None else 0
        )
        quantity = max(0, min(max_by_risk, max_by_capital, max_by_volume))
        if quantity <= 0:
            records.append({**common, "fill_status": "not_filled", "exit_reason": "position_or_volume_limit"})
            index += 1
            continue
        exit_index = min(index + int(profile["max_holding_sessions"]) - 1, len(rows) - 1)
        reference_exit = float(rows[exit_index]["close"])
        exit_reason = "maximum_holding_close"
        for candidate in range(index, exit_index + 1):
            bar = rows[candidate]
            if candidate > index and bar["open"] <= levels["stop"]:
                reference_exit, exit_reason, exit_index = float(bar["open"]), "gap_stop", candidate
                break
            if candidate > index and bar["open"] >= levels["target_low"]:
                reference_exit, exit_reason, exit_index = float(bar["open"]), "gap_target", candidate
                break
            stop_hit = float(bar["low"]) <= levels["stop"]
            target_hit = float(bar["high"]) >= levels["target_low"]
            if stop_hit:
                reference_exit = levels["stop"]
                exit_reason = "stop_before_target_when_intraday_sequence_unknown" if target_hit else "stop"
                exit_index = candidate
                break
            if target_hit:
                reference_exit, exit_reason, exit_index = levels["target_low"], "target", candidate
                break
        exit_price = reference_exit * (1 - slippage)
        entry_commission = quantity * entry_price * commission
        exit_commission = quantity * exit_price * commission
        gross_pnl = quantity * (reference_exit - reference_entry)
        net_pnl = quantity * (exit_price - entry_price) - entry_commission - exit_commission
        equity += net_pnl
        equity_curve.append(equity)
        records.append({
            **common,
            "fill_status": "filled", "quantity": quantity,
            "order_type": "buy_limit",
            "entry_limit_price": entry_limit,
            "entry_fill_rule": "adverse_slippage_capped_at_buy_limit",
            "entry_date": day["session_date"], "entry_price_before_slippage": reference_entry,
            "entry_price": entry_price, "exit_date": rows[exit_index]["session_date"],
            "exit_price_before_slippage": reference_exit, "exit_price": exit_price,
            "exit_reason": exit_reason, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
            "entry_commission": entry_commission,
            "exit_commission": exit_commission,
            "commission_cost": entry_commission + exit_commission,
            "liquidity_reference_volume": known_volume,
            "liquidity_reference_lookback_sessions": volume_lookback,
            "liquidity_reference_end_date": rows[index - 1]["session_date"],
            "liquidity_reference_source": "median_completed_daily_volume_before_order_date",
            "entry_row_index": index,
            "exit_row_index": exit_index,
            "equity_before_entry": equity - net_pnl,
            "net_return_on_position_pct": net_pnl / (quantity * entry_price) * 100,
        })
        index = exit_index + 1

    filled = [item for item in records if item["fill_status"] == "filled"]
    wins = [item for item in filled if item["net_pnl"] > 0]
    losses = [item for item in filled if item["net_pnl"] < 0]
    gross_wins = sum(item["net_pnl"] for item in wins)
    gross_losses = -sum(item["net_pnl"] for item in losses)
    daily_curve = _daily_equity_curve(rows, first_evaluation_index, starting_cash, filled)
    daily_values = [float(item["equity"]) for item in daily_curve]
    sharpe, sharpe_reason = _annualized_sharpe(daily_curve)
    holding_drawdowns = []
    for item in filled:
        trade_curve = [float(item["equity_before_entry"])] + [
            float(point["equity"])
            for point in daily_curve
            if item["entry_date"] <= point["session_date"] <= item["exit_date"]
        ]
        trade_drawdown = _max_drawdown(trade_curve) * 100 if trade_curve else 0.0
        item["holding_period_max_drawdown_pct"] = trade_drawdown
        holding_drawdowns.append(trade_drawdown)
    first_index = first_evaluation_index
    if first_index is None:
        buy_hold_return = None
    else:
        buy_price = float(rows[first_index]["open"]) * (1 + slippage)
        sell_price = float(rows[-1]["close"]) * (1 - slippage)
        buy_hold_return = ((sell_price * (1 - commission)) / (buy_price * (1 + commission)) - 1) * 100
    summary = {
        "status": "available" if filled else "unavailable",
        "reason": None if filled else (
            "no_qualifying_out_of_sample_signals" if not records else "no_filled_out_of_sample_trades"
        ),
        "method": "rolling_walk_forward_non_overlapping_long_only",
        "window": window,
        "horizon": name,
        "walk_forward_evaluation_count": evaluation_count,
        "rule_rejected_count": rule_rejected_count,
        "qualifying_signal_count": len(records),
        "trade_count": len(filled),
        "unfilled_count": len(records) - len(filled),
        "win_rate": len(wins) / len(filled) if filled else None,
        "net_return_pct": (equity / starting_cash - 1) * 100 if filled else None,
        "max_drawdown_pct": _max_drawdown(daily_values) * 100 if daily_values else None,
        "closed_trade_only_max_drawdown_pct": _max_drawdown(equity_curve) * 100 if filled else None,
        "holding_period_max_drawdown_pct": max(holding_drawdowns) if holding_drawdowns else None,
        "sharpe_ratio_annualized": sharpe,
        "sharpe_ratio_reason": sharpe_reason,
        "sharpe_risk_free_rate": 0.0,
        "daily_equity_curve": daily_curve,
        "profit_factor": gross_wins / gross_losses if gross_losses else None,
        "profit_factor_reason": "no_losing_trades" if wins and not losses else None,
        "average_profit_loss_ratio": (
            (gross_wins / len(wins)) / (gross_losses / len(losses)) if wins and losses else None
        ),
        "baselines": {"buy_and_hold_net_return_pct": buy_hold_return, "cash_return_pct": 0.0},
        "leakage_check_passed": all(item["training_end"] < item["signal_date"] for item in records),
        "news_conditioning": "not_backtested_point_in_time_news_unavailable",
        "sample_assessment": _sample_assessment(len(filled)),
        "trade_result_uncertainty": _trade_uncertainty(filled, len(wins)),
        "assumptions": dict(assumptions),
    }
    return summary, records


def build_us_trade_backtest(
    market_data: Mapping[str, Any],
    *,
    assumptions: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Run fixed, out-of-sample strategy tests without historical news leakage."""
    configured = dict(BACKTEST_ASSUMPTIONS)
    if assumptions:
        configured.update({key: float(value) for key, value in assumptions.items() if key in configured})
    invalid = (
        configured["starting_cash"] <= 0
        or not 0 < configured["risk_budget_pct"] <= 1
        or not 0 < configured["max_position_pct"] <= 1
        or configured["commission_bps_per_side"] < 0
        or configured["slippage_bps_per_side"] < 0
        or not 0 < configured["max_volume_participation"] <= 1
    )
    base = {
        "schema_version": 1,
        "model_version": MODEL_VERSION,
        "code": market_data.get("code"),
        "status": "unavailable",
        "price_basis": market_data.get("price_basis"),
        "execution_enabled": False,
    }
    if invalid:
        return {**base, "reason": "invalid_backtest_assumptions", "horizons": {}, "rows": []}
    series = ((market_data or {}).get("series") or {}).get("1d") or {}
    rows, warnings = _prepare_daily_rows(
        series.get("rows") or (),
        price_adjustment=str(series.get("price_adjustment") or "unknown"),
        volume_adjustment=str(series.get("volume_adjustment") or "unknown"),
    )
    if market_data.get("price_basis") != "provider_prices_split_adjusted_volume_split_adjusted":
        return {**base, "reason": "market_adjustment_basis_unreliable", "horizons": {}, "rows": [], "warnings": warnings}
    if not rows or market_data.get("daily_indicators_date") != rows[-1]["session_date"]:
        return {**base, "reason": "daily_data_missing_stale_or_not_cut_off", "horizons": {}, "rows": [], "warnings": warnings}
    atr = _causal_atr14(rows)
    sample_rows = _samples(rows, atr)
    snapshots = _indicator_snapshots(rows)
    summaries: Dict[str, Any] = {}
    output_rows: List[Dict[str, Any]] = []
    for name, profile in HORIZONS.items():
        summary, records = _strategy_window(rows, atr, sample_rows, snapshots, name, profile, configured)
        summaries[name] = summary
        output_rows.extend(records)
    available = any(item["status"] == "available" for item in summaries.values())
    return {
        **base,
        "status": "available" if available else "unavailable",
        "reason": None if available else "no_horizon_has_filled_out_of_sample_trades",
        "horizons": summaries,
        "rows": output_rows,
        "warnings": warnings,
        "limitations": [
            "historical_point_in_time_news_is_unavailable_and_not_used",
            "daily_ohlcv_cannot_reconstruct_intraday_execution_sequence",
            "position_size_uses_only_completed_historical_volume_known_before_order_date",
            "buy_limit_fills_never_exceed_the_declared_entry_limit",
            "same_bar_stop_and_target_is_scored_as_stop_conservatively",
            "touch_probability_is_not_profit_probability",
            "results_are_research_outputs_not_execution_evidence",
        ],
    }


def save_trade_sidecars(markdown_path: str, results: Sequence[Any]) -> None:
    analyses = [getattr(result, "us_trade_analysis", None) for result in results]
    analyses = [item for item in analyses if isinstance(item, Mapping)]
    if not analyses:
        return
    path = Path(markdown_path)

    def without_rows(item: Mapping[str, Any]) -> Dict[str, Any]:
        payload = dict(item)
        backtest = payload.get("strategy_backtest")
        if isinstance(backtest, Mapping):
            payload["strategy_backtest"] = {key: value for key, value in backtest.items() if key != "rows"}
        return payload

    _write_atomic(path.with_suffix(".trade.json"), lambda stream: json.dump(
        {"schema_version": 1, "stocks": [without_rows(item) for item in analyses]},
        stream, ensure_ascii=False, indent=2, allow_nan=False,
    ))
    rows = [
        {"code": item.get("code"), **row}
        for item in analyses
        for row in ((item.get("strategy_backtest") or {}).get("rows") or ())
    ]
    if not rows:
        return

    def emit_csv(stream) -> None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    _write_atomic(path.with_suffix(".trade_backtest.csv"), emit_csv)


def trade_report_lines(analysis: Optional[Mapping[str, Any]], language: str = "zh") -> List[str]:
    if not analysis:
        return []
    english = language == "en"
    lines = ["", f"## {'US trade decision support (deterministic, USD)' if english else '美股买卖辅助分析（确定性规则，USD）'}", ""]
    lines.append(
        f"- {'Symbol / forecast date' if english else '股票代码 / 预测交易日'} · "
        f"{analysis.get('code')} / {analysis.get('forecast_date') or 'N/A'}"
    )
    lines.append(
        f"- {'Execution / broker integration' if english else '交易执行 / 券商连接'} · "
        f"{analysis.get('execution_enabled', False)} / {analysis.get('broker_integration', False)}"
    )
    if analysis.get("status") != "available":
        lines.append(f"- {'Signal unavailable' if english else '信号不可用'} · {analysis.get('reason')}")
    else:
        gate = analysis.get("news_gate") or {}
        lines.append(
            f"- {'News gate' if english else '新闻门禁'} · "
            f"{gate.get('actionability')} / {gate.get('reason') or 'N/A'}"
        )
        lines.extend((
            "",
            "| Horizon | Window | Signal | Entry zone | Stop | Take-profit zone | R/R | Max holding |",
            "|---|---:|---|---|---:|---|---:|---:|",
        ))
        for name in ("short", "swing", "long"):
            item = (analysis.get("horizons") or {}).get(name, {})
            if item.get("status") != "available":
                lines.append(f"| {name} | {item.get('window', 'N/A')} | unavailable | {item.get('reason')} | N/A | N/A | N/A | N/A |")
                continue
            entry, target = item["entry_zone"], item["take_profit_zone"]
            lines.append(
                f"| {name} | {item['window']} | {item['signal']} | "
                f"[{entry[0]:.4f}, {entry[1]:.4f}] | {item['stop_reference']:.4f} | "
                f"[{target[0]:.4f}, {target[1]:.4f}] | {item['reward_risk_ratio']:.2f} | "
                f"{item['max_holding_sessions']} |"
            )
            for probability in item.get("target_touch_probabilities") or ():
                if probability.get("status") != "available":
                    continue
                interval = probability["confidence_interval_95"]
                lines.append(
                    f"- {name} {probability['target_label']} "
                    f"{'touch probability' if english else '历史触及概率'} · "
                    f"USD {probability['target_price']:.4f}: {probability['probability']:.1%} "
                    f"(95% CI {interval[0]:.1%}-{interval[1]:.1%}, N={probability['sample_size']}); "
                    f"{'not profit probability' if english else '不等同于盈利概率'}"
                )
        lines.extend(("", f"### {'Position context and invalidation' if english else '持仓与失效条件'}", ""))
        for name, item in (analysis.get("horizons") or {}).items():
            if item.get("status") != "available":
                continue
            sizing = item.get("position_sizing") or {}
            lines.append(
                f"- {name} · {'additional quantity' if english else '参考新增数量'} "
                f"{sizing.get('recommended_additional_quantity', 'N/A')} · "
                f"{'conditions' if english else '条件'}: {', '.join(item.get('invalidation_conditions') or ())}"
            )
    backtest = analysis.get("strategy_backtest") or {}
    lines.extend(("", f"### {'Out-of-sample strategy backtest' if english else '样本外交易策略回测'}", ""))
    lines.extend((
        "| Horizon | Window | Trades / unfilled | Win rate | Net return | MTM max drawdown | Holding max drawdown | Sharpe | Profit factor | Avg P/L | Buy & hold | Cash |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ))
    for name in ("short", "swing", "long"):
        item = (backtest.get("horizons") or {}).get(name, {})
        if item.get("status") != "available":
            lines.append(f"| {name} | {item.get('window', 'N/A')} | {item.get('trade_count', 0)} / {item.get('unfilled_count', 0)} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.00% |")
            continue
        baseline = item.get("baselines") or {}
        values = {
            "win": item["win_rate"], "net": item["net_return_pct"], "drawdown": item["max_drawdown_pct"],
            "holding_drawdown": item.get("holding_period_max_drawdown_pct"),
            "sharpe": item.get("sharpe_ratio_annualized"),
            "profit": item.get("profit_factor"), "ratio": item.get("average_profit_loss_ratio"),
            "hold": baseline.get("buy_and_hold_net_return_pct"),
        }
        profit_text = f"{values['profit']:.3f}" if values["profit"] is not None else "N/A"
        ratio_text = f"{values['ratio']:.3f}" if values["ratio"] is not None else "N/A"
        holding_drawdown_text = (
            f"{values['holding_drawdown']:.2f}%" if values["holding_drawdown"] is not None else "N/A"
        )
        sharpe_text = f"{values['sharpe']:.3f}" if values["sharpe"] is not None else "N/A"
        lines.append(
            f"| {name} | {item['window']} | {item['trade_count']} / {item['unfilled_count']} | "
            f"{values['win']:.1%} | {values['net']:.2f}% | {values['drawdown']:.2f}% | "
            f"{holding_drawdown_text} | {sharpe_text} | {profit_text} | {ratio_text} | "
            f"{values['hold']:.2f}% | 0.00% |"
        )
        assessment = item.get("sample_assessment") or {}
        interval = (item.get("trade_result_uncertainty") or {}).get("win_rate_confidence_interval_95")
        interval_text = (
            f"{interval[0]:.1%}-{interval[1]:.1%}" if isinstance(interval, list) and len(interval) == 2 else "N/A"
        )
        lines.append(
            f"- {name} · {'sample assessment' if english else '样本评估'}: "
            f"{assessment.get('status', 'unavailable')} / "
            f"{'strategy reliability not established' if english else '策略可靠性未建立'}; "
            f"{'win-rate 95% CI' if english else '胜率 95% 区间'} {interval_text}"
        )
    assumptions = backtest.get("horizons", {}).get("short", {}).get("assumptions") or {}
    if assumptions:
        lines.append(
            f"- {'Cost/fill assumptions' if english else '成本与成交假设'} · "
            f"commission {assumptions.get('commission_bps_per_side')} bps/side; "
            f"slippage {assumptions.get('slippage_bps_per_side')} bps/side; "
            f"volume participation <= {assumptions.get('max_volume_participation', 0):.1%}; "
            f"{'volume uses completed historical sessions only; entry is a capped buy-limit fill' if english else '成交量仅使用下单前已完成历史日；入场按不超过上限的买入限价成交'}"
        )
    lines.append(
        "- Decision support only; conditional levels are not orders, guarantees, or personalized investment advice."
    )
    return lines
