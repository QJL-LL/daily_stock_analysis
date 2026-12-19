"""US report checks for same-session quote freshness and executable trade levels."""

import math
import re
from datetime import datetime, time
from zoneinfo import ZoneInfo

from src.services.news_quality import parse_timestamp
from src.services.us_quant import MA_WINDOWS, volume_label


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
    quote_phase = quote.get("quote_session")
    delay = quote.get("delay_minutes")
    phase = phase_context.get("phase")
    status = "unverified"
    if price is None:
        status = "unavailable"
    elif source in {"fallback", "stooq"} or quote_phase == "daily_reference" or (quote.get("fallback_from") and not timestamp):
        status = "fallback"
    elif quote.get("currency") not in (None, "USD"):
        status = "unverified"
    elif quote.get("is_stale") is True or _positive(delay) is not None:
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
            phase_matches = (
                (phase == "premarket" and premarket and quote_phase in (None, "premarket"))
                or (phase in {"intraday", "closing_auction"} and local.time() >= time(9, 30)
                    and quote_phase in (None, "regular"))
                or (phase == "postmarket" and quote_phase == "postmarket" and time(13) <= local.time() < time(20))
            )
            if phase_matches and (source != "yahoo_finance" or delay == 0):
                status = "realtime"
    return {
        "status": status, "provider": quote.get("quote_provider") or source, "source_kind": source,
        "price": price, "currency": quote.get("currency") or "USD",
        "market_phase": quote_phase, "reported_delay_minutes": delay,
        "observed_age_seconds": (now - timestamp).total_seconds() if now and timestamp else None,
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


_NON_US_CURRENCY = re.compile(r"人民币|\b(?:CNY|RMB|CNH|HKD|JPY|EUR)\b|[￥¥]|\d\s*元", re.I)


def project_us_quant(result, market_data, quality):
    """Replace model-derived numerical fields with the independently calculated US series."""
    result.us_market_data = market_data
    market_data["quote"] = quality
    stats = market_data["indicators"]
    language = getattr(result, "report_language", "zh")
    ratio = stats.get("volume_ratio20")
    label = volume_label(ratio, language)
    result.volume_analysis = label if ratio is None else f"{ratio:.2f} · {label}"
    dash = result.dashboard if isinstance(result.dashboard, dict) else {}
    result.dashboard = dash
    prior = dash.get("data_perspective") or {}
    price = {f"ma{n}": stats.get(f"ma{n}") for n in MA_WINDOWS}
    price.update(currency="USD", current_price=quality["price"] if quality["status"] == "realtime" else None,
                 support_level=stats.get("support"), resistance_level=stats.get("resistance"))
    dash["data_perspective"] = {
        "price_position": price,
        "volume_analysis": {"volume_ratio": ratio, "volume_status": label,
                            "volume_meaning": result.volume_analysis},
    }
    if isinstance(prior, dict) and "price_sanity" in prior:
        dash["data_perspective"]["price_sanity"] = prior["price_sanity"]
    result.ma_analysis = " · ".join(
        f"MA{n} USD {value:.2f}" for n in MA_WINDOWS if (value := stats.get(f"ma{n}")) is not None
    )


def public_score(result):
    evidence = getattr(result, "news_evidence", None) or {}
    quality = evidence.get("market_data_quality") or {}
    return None if quality.get("score_status") == "withheld" else getattr(result, "sentiment_score", None)


def score_label(result):
    value = public_score(result)
    return "—" if value is None else str(value)


def enforce_us_public_decision(result, quality, evidence):
    """Fail closed across display surfaces when inputs cannot support action."""
    dash = result.dashboard
    language = getattr(result, "report_language", "zh")
    text = {
        "en": "Observe only until quote freshness and trade levels are verified.",
        "ko": "유효 시세와 거래 가격 확인 전까지 관찰.",
    }.get(language, "仅观察，等待实时报价和交易点位校验")
    claims = evidence.get("analysis_claims", ())
    citeable = [claim for claim in claims if claim["status"] == "cited_ai_inference"
                and not _NON_US_CURRENCY.search(claim["text"])]
    insufficient_news = not evidence.get("latest_news_event_count") or not citeable
    evidence["unverified_claim_count"] = len(claims) - len(citeable)
    evidence["analysis_claims"] = [] if insufficient_news or quality["status"] != "realtime" else citeable
    if insufficient_news:
        result.risk_warning = {"en": "No eligible news evidence to assess material news risk.",
                               "ko": "중대한 뉴스 위험을 평가할 검증 가능한 근거가 없습니다."}.get(
            language, "缺少可追溯的近期直接新闻，重大新闻风险未能确认",
        )
        result.news_summary = ""
        dash["intelligence"] = {}
    battle = dash.get("battle_plan")
    invalid_currency = _NON_US_CURRENCY.search(" ".join(map(str, (
        battle or {}, dash.get("core_conclusion") or {}, getattr(result, "analysis_summary", ""),
        getattr(result, "operation_advice", ""), getattr(result, "risk_warning", ""),
    ))))
    for name in ("short_term_outlook", "medium_term_outlook", "technical_analysis", "trend_analysis",
                 "fundamental_analysis", "sector_position", "company_highlights", "market_sentiment",
                 "hot_topics", "pattern_analysis", "buy_reason"):
        if hasattr(result, name):
            setattr(result, name, "")
    if quality["trade_levels_status"] == "validated" and not invalid_currency and not insufficient_news:
        verified_note = {"en": "Quote and trade levels passed the numeric checks. See the cited news evidence.",
                         "ko": "시세 및 거래 가격이 수치 검사를 통과했습니다. 인용된 뉴스를 확인하세요."}.get(
            language, "报价和交易点位通过数值校验，新闻判断见证据区",
        )
        result.analysis_summary = result.key_points = result.risk_warning = verified_note
        core = dash.get("core_conclusion")
        if isinstance(core, dict):
            core["one_sentence"] = verified_note
            core["position_advice"] = {"no_position": verified_note, "has_position": verified_note}
        if isinstance(battle, dict):
            dash["battle_plan"] = {"sniper_points": battle.get("sniper_points") or {}}
        return
    if quality["trade_levels_status"] == "validated" and insufficient_news and not invalid_currency:
        text = {"en": "Observe the verified market data. Material news risk is unverified.",
                "ko": "확인된 시세를 관찰합니다. 중대한 뉴스 위험은 미확인입니다."}.get(
            language, "观察已核验行情，重大新闻风险未能确认",
        )
    quality["trade_levels_status"] = "withheld"
    quality["score_status"] = "withheld"
    result.sentiment_score = 50  # Existing numeric wire contract; not an actionable score.
    result.action = "watch"
    result.decision_type = "hold"
    result.action_label = {"en": "Watch", "ko": "관찰"}.get(language, "观望")
    result.operation_advice = result.action_label
    result.trend_prediction = {"en": "Unverified", "ko": "미확인"}.get(language, "待核验")
    result.confidence_level = {"en": "Low", "ko": "낮음"}.get(language, "低")
    result.analysis_summary = text
    result.key_points = text
    result.buy_reason = ""
    result.risk_warning = text if not insufficient_news else result.risk_warning
    dash["core_conclusion"] = {
        "one_sentence": text, "signal_type": result.action_label, "time_sensitivity": result.action_label,
        "position_advice": {"no_position": text, "has_position": text},
    }
    dash["battle_plan"] = {}
    dash["phase_decision"] = {"next_check_time": quality.get("next_check_time"), "immediate_action": text}
    # Keep the deterministic Pipeline explanation. Unlike model-authored
    # strategy/signal payloads, it records how the public action was derived
    # and remains useful when the fail-closed policy withholds trade levels.
    for key in ("strategy_synthesis", "signal_attribution"):
        dash.pop(key, None)
