"""Deterministic US trade-planning helpers built on audited V1.3 inputs.

The module produces conditional reference levels, never orders.  LLM output is
not an input.  Unverified news can only reduce actionability; it cannot create
or strengthen a trade signal.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional


MODEL_VERSION = "us_trade_assistant_v1_4"
HORIZONS = {
    "short": {"window": 60, "minimum_reward_risk": 1.5, "max_holding_sessions": 3},
    "swing": {"window": 120, "minimum_reward_risk": 2.0, "max_holding_sessions": 20},
    "long": {"window": 252, "minimum_reward_risk": 2.5, "max_holding_sessions": 126},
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


def _horizon_plan(
    name: str,
    profile: Mapping[str, Any],
    forecast: Mapping[str, Any],
    indicators: Mapping[str, Any],
    technical: Mapping[str, Any],
    news: Mapping[str, Any],
    portfolio: Mapping[str, Any],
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
        return {"status": "unavailable", "horizon": name, "window": window, "reason": "invalid_level_relationship"}
    reward_risk = reward / risk
    minimum_rr = float(profile["minimum_reward_risk"])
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
        "entry_rule": "limit_or_better_only_after_price_enters_zone; no_market_chasing",
        "stop_reference": stop,
        "take_profit_zone": [target_low, target_high],
        "reward_risk_ratio": reward_risk,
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
        ],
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
    horizons = {
        name: _horizon_plan(name, profile, forecast, indicators, technical, news, portfolio)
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
        "technical": technical,
        "news_gate": news,
        "portfolio_inputs": portfolio,
        "horizons": horizons,
        "disclaimer": "decision_support_only_not_investment_advice_or_trade_execution",
    }
