"""US report checks for same-session quote freshness and executable trade levels."""

import math
import re
from datetime import datetime, time
from zoneinfo import ZoneInfo

from src.services.news_quality import parse_timestamp


def _positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 and not isinstance(value, bool) else None


def assess_us_quote(quote, phase_context):
    now = parse_timestamp(phase_context.get("market_local_time"))
    timestamp = parse_timestamp(quote.get("provider_timestamp"))
    price = _positive(quote.get("price"))
    source = quote.get("source")
    source = getattr(source, "value", source)
    phase = phase_context.get("phase")
    status = "unverified"
    if price is None:
        status = "unavailable"
    elif quote.get("fallback_from") or str(source or "").casefold() == "fallback":
        status = "fallback"
    elif quote.get("is_stale") is True:
        status = "delayed"
    elif isinstance(quote.get("quote_date"), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", quote["quote_date"]) and (
        quote["quote_date"] < str(phase_context.get("session_date") or "")
    ):
        status = "delayed"
    elif now is not None and timestamp is not None:
        local = timestamp.astimezone(ZoneInfo("America/New_York"))
        quote_age = (now - timestamp).total_seconds()
        session_matches = local.date().isoformat() == phase_context.get("session_date")
        premarket = time(4, 0) <= local.time() < time(9, 30)
        if not session_matches or quote_age > 300:
            status = "delayed"
        elif phase_context.get("is_trading_day") is True and 0 <= quote_age <= 300:
            if (phase == "premarket" and premarket) or (
                phase in {"intraday", "closing_auction"} and local.time() >= time(9, 30)
            ):
                status = "realtime"
    return {
        "status": status, "provider": source, "price": price,
        "provider_timestamp": timestamp.isoformat() if timestamp else None,
        "quote_date": str(quote.get("quote_date") or "") or None,
        "trade_levels_status": "pending" if status == "realtime" else "withheld",
    }


def next_us_check(phase_context, trading_dates, next_trading_date):
    """Use the exchange calendar and New York time. Missing calendars fail closed."""
    now = parse_timestamp(phase_context.get("market_local_time"))
    if now is None:
        return None
    now = now.astimezone(ZoneInfo("America/New_York"))
    today = now.date()
    opening = datetime.combine(today, time(9, 30), now.tzinfo)
    if now < opening and today.weekday() < 5:
        sessions = trading_dates("us", today, today)
        if sessions is not None and len(sessions):
            return opening.isoformat()
    session = next_trading_date("us", today)
    if session is None or session <= today or session.weekday() >= 5:
        return None
    return datetime.combine(session, time(9, 30), now.tzinfo).isoformat()


_MA = re.compile(r"^\s*MA\s*(5|10|20|60)\s*[:：=]\s*\$?\s*(\d+(?:\.\d+)?)\s*$", re.I)


def check_trade_levels(points, parsed, signals):
    warnings = []
    resolved = dict(parsed)
    for key in ("ideal_buy", "secondary_buy", "stop_loss", "take_profit"):
        raw = points.get(key)
        if isinstance(raw, str) and (match := _MA.fullmatch(raw)):
            expected = _positive(signals.get(f"ma{match[1]}"))
            tolerance = 0.5 * 10 ** -len(match[2].partition(".")[2])
            resolved[key] = float(match[2])
            if expected is None or abs(expected - resolved[key]) > tolerance + 1e-8:
                warnings.append(f"indicator_mismatch_{key}")
        elif raw not in (None, "") and _positive(resolved.get(key)) is None:
            warnings.append(f"unresolved_{key}")
    entries = [_positive(resolved.get(key)) for key in ("ideal_buy", "secondary_buy")]
    entries = [value for value in entries if value is not None]
    stop, target = (_positive(resolved.get(key)) for key in ("stop_loss", "take_profit"))
    if not entries or stop is None or target is None:
        warnings.append("incomplete_or_unresolved_levels")
    elif any(not stop < entry < target for entry in entries):
        warnings.append("stop_entry_target_order")
    elif any(target - entry < entry - stop for entry in entries):
        warnings.append("reward_risk_below_1")
    return warnings


def apply_us_report_quality(result, quality, phase_context, trading_dates, next_trading_date, signals):
    dash = result.dashboard if isinstance(result.dashboard, dict) else {}
    result.dashboard = dash
    phase = dash.get("phase_decision")
    if not isinstance(phase, dict):
        phase = {}
        dash["phase_decision"] = phase
    phase["next_check_time"] = next_us_check(phase_context, trading_dates, next_trading_date)
    data = dash.get("data_perspective") or {}
    parsed = data.get("price_sanity") if isinstance(data, dict) else {}
    battle = dash.get("battle_plan")
    points = battle.get("sniper_points") if isinstance(battle, dict) else {}
    warnings = check_trade_levels(
        points if isinstance(points, dict) else {},
        parsed if isinstance(parsed, dict) else {},
        signals,
    ) if quality["status"] == "realtime" else []
    quality["trade_levels_status"] = "withheld" if warnings or quality["status"] != "realtime" else "validated"
    quality["trade_level_warnings"] = warnings
    quality["next_check_time"] = phase["next_check_time"]
    if quality["trade_levels_status"] == "withheld":
        if quality["status"] != "realtime":
            result.current_price = None
            result.change_pct = None
        if isinstance(battle, dict):
            for key in ("sniper_points", "position_strategy", "action_checklist"):
                battle.pop(key, None)
        if isinstance(data, dict):
            data.pop("price_sanity", None)
        language = getattr(result, "report_language", "zh")
        phase["immediate_action"] = {
            "en": "Wait for a valid quote and verified trade levels.",
            "ko": "유효 시세와 거래 가격 확인 후 판단.",
        }.get(language, "待行情及交易点位校验通过后再判断")
