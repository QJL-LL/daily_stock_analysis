"""Collect validated US bar data and write audit-ready report sidecars."""

import csv
import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import pandas as pd

from src.services.news_quality import parse_timestamp
from src.services.us_quant import FORMULAS, _number, calculate_daily, volume_label


logger = logging.getLogger(__name__)
INTERVALS = {"1d": None, "5m": 5, "15m": 15, "60m": 60}
OHLCV = ("open", "high", "low", "close", "volume")
NY = "America/New_York"
ADJUSTMENT_BASES = {"split_adjusted", "unadjusted", "unknown"}


def _adjustment_basis(frame, key):
    value = str(getattr(frame, "attrs", {}).get(key) or "unknown").strip().lower()
    return value if value in ADJUSTMENT_BASES else "unknown"


def _bounds(calendar, day):
    if calendar is None:
        return None
    try:
        session = pd.Timestamp(day)
        if not calendar.is_session(session):
            return None
        return calendar.session_open(session).to_pydatetime(), calendar.session_close(session).to_pydatetime()
    except (ValueError, KeyError):
        return None


def _normalize(frame, interval, now, end, calendar, sessions):
    rows = {}
    bounds_cache = {}
    if not isinstance(frame, pd.DataFrame):
        return []
    for stamp, values in frame.iterrows():
        if not isinstance(stamp, (pd.Timestamp, datetime)) or pd.isna(stamp):
            continue
        data = {key: _number(pd.to_numeric(values.get(key.title()), errors="coerce")) for key in OHLCV}
        if any(value is None for value in data.values()) or data["volume"] < 0:
            continue
        if not 0 < data["low"] <= min(data["open"], data["close"]) <= max(data["open"], data["close"]) <= data["high"]:
            continue
        instant = stamp.to_pydatetime() if isinstance(stamp, pd.Timestamp) else stamp
        local = instant.astimezone(ZoneInfo(NY)) if instant.tzinfo else instant
        day = instant.date() if interval == "1d" else local.date()
        if interval == "1d":
            if (end is None or day > end or day < end - timedelta(days=730)
                    or day.weekday() >= 5 or (sessions is not None and day not in sessions)):
                continue
            row = {"session_date": day.isoformat(), "market_phase": "regular",
                   "timestamp": None, "bar_end": None, "atr14": None, "gap_pct": None, "adj_close": _number(pd.to_numeric(
                       values.get("Adj Close"), errors="coerce",
                   )), "split_ratio": _number(pd.to_numeric(
                       values.get("Stock Splits"), errors="coerce",
                   )) or 0.0, **data}
            key = day
        else:
            if instant.tzinfo is None:
                continue
            if day not in bounds_cache:
                bounds_cache[day] = _bounds(calendar, day)
            bounds = bounds_cache[day]
            if bounds is None:
                continue
            opening, closing = bounds
            nominal_end = instant + timedelta(minutes=INTERVALS[interval])
            start_extended = local.replace(hour=4, minute=0, second=0, microsecond=0)
            end_extended = local.replace(hour=20, minute=0, second=0, microsecond=0)
            if not start_extended <= local < end_extended:
                continue
            if instant < opening:
                phase, cutoff = "premarket", opening
            elif instant < closing:
                phase, cutoff = "regular", closing
            else:
                phase, cutoff = "postmarket", end_extended
            # A provider OHLC crossing a phase boundary cannot be split losslessly.
            bar_end = nominal_end
            if bar_end > cutoff or bar_end > now or bar_end <= instant:
                continue
            row = {"session_date": day.isoformat(), "market_phase": phase,
                   "timestamp": instant.astimezone(timezone.utc).isoformat(),
                   "bar_end": bar_end.astimezone(timezone.utc).isoformat(), **data}
            key = instant
        # Do not let a duplicate provider timestamp contribute twice.
        rows.setdefault(key, row)
    return [rows[key] for key in sorted(rows)]


def _vwap(rows, calendar, now, today):
    bounds = _bounds(calendar, today)
    if bounds is None:
        return None
    opening, closing = bounds
    expected = int((min(now, closing) - opening).total_seconds() // 300)
    regular = [row for row in rows if row["session_date"] == today.isoformat()
               and row["market_phase"] == "regular"]
    if expected < 3 or len(regular) != expected:
        return None
    if any(parse_timestamp(row["timestamp"]) != opening + timedelta(minutes=5 * index)
           for index, row in enumerate(regular)):
        return None
    total = sum(row["volume"] for row in regular)
    if total <= 0:
        return None
    return {
        "value": sum((row["high"] + row["low"] + row["close"]) * row["volume"] / 3 for row in regular) / total,
        "session_date": today.isoformat(), "as_of": regular[-1]["bar_end"],
        "bar_count": len(regular), "kind": "bar_vwap_estimate",
    }


def collect_us_market_data(code, phase, fetch, calendar, reference=None):
    """Fetch four independent windows with the caller's existing provider."""
    now = parse_timestamp(phase.get("market_local_time"))
    try:
        end = date.fromisoformat(phase["effective_daily_bar_date"])
    except (KeyError, TypeError, ValueError):
        end = None
    sessions = None
    if now is not None and end is not None and calendar is not None:
        try:
            sessions = [value.date() for value in calendar.sessions_in_range(end - timedelta(days=730), end)]
        except (KeyError, ValueError):
            pass
    series = {}
    for interval in INTERVALS:
        rows, reason = [], None
        price_adjustment = volume_adjustment = "unknown"
        if now is None or (interval == "1d" and end is None):
            reason = "missing_analysis_time_or_daily_cutoff"
        elif interval != "1d" and calendar is None:
            reason = "calendar_unavailable"
        else:
            try:
                frame = fetch(interval, end)
            except Exception as exc:
                # Optional upstream request: preserve other intervals and expose a sanitized reason.
                logger.warning("US market history %s %s failed: %s", code, interval, type(exc).__name__)
                reason = type(exc).__name__
            else:
                price_adjustment = _adjustment_basis(frame, "price_adjustment")
                volume_adjustment = _adjustment_basis(frame, "volume_adjustment")
                rows = _normalize(frame, interval, now, end, calendar, set(sessions) if sessions is not None else None)
                if not rows:
                    reason = "no_valid_complete_bars"
        series[interval] = {
            "status": "available" if rows else "unavailable",
            "reason": reason,
            "price_adjustment": price_adjustment,
            "volume_adjustment": volume_adjustment,
            "rows": rows,
        }
    daily = series["1d"]
    stats, daily["rows"] = calculate_daily(
        daily["rows"], [day.isoformat() for day in sessions] if sessions is not None else None, reference,
    )
    expected_year = (
        [day.isoformat() for day in sessions if day >= (pd.Timestamp(end) - pd.DateOffset(years=1)).date()]
        if sessions is not None else None
    )
    actual = {row["session_date"] for row in daily["rows"]}
    daily["missing_sessions_last_year"] = sorted(set(expected_year) - actual) if expected_year is not None else None
    daily["complete_last_year"] = (
        bool(expected_year) and not daily["missing_sessions_last_year"] if expected_year is not None else None
    )
    if daily["rows"] and daily["complete_last_year"] is not True:
        daily.update(status="partial", reason="calendar_unavailable" if sessions is None else "missing_daily_sessions")
    if daily["rows"] and end is not None and daily["rows"][-1]["session_date"] != end.isoformat():
        stats = {}
    vw = _vwap(series["5m"]["rows"], calendar, now, now.astimezone(ZoneInfo(NY)).date()) if now is not None else None
    return {
        "code": code, "currency": "USD", "source": "yahoo_finance", "timezone": NY,
        "price_basis": (
            f"provider_prices_{daily['price_adjustment']}_volume_{daily['volume_adjustment']}"
        ),
        "requested_windows": {"1d": "730 calendar days ending at the last completed session",
                              "5m": "5d", "15m": "5d", "60m": "5d"},
        "as_of": now.isoformat() if now else None,
        "daily_indicators_date": daily["rows"][-1]["session_date"] if stats else None,
        "levels_reference_kind": "verified_quote" if reference is not None else "last_complete_daily_close",
        "indicators": stats, "volume_description": volume_label(stats.get("volume_ratio20")),
        "vwap": vw, "series": series,
    }


def market_report_lines(record, language):
    if not record:
        return []
    def label(zh, en, ko):
        return {"en": en, "ko": ko}.get(language, zh)

    missing = label("缺失", "Unavailable", "정보 없음")
    quote = record.get("quote") or {}
    daily = record["series"]["1d"]
    stats = record["indicators"]
    lines = ["", f"## {label('美股行情与独立量化指标（USD）', 'US market data and independent indicators (USD)', '미국 시세 및 독립 지표 (USD)')}", ""]
    provider = quote.get("provider") or missing
    stamp = quote.get("provider_timestamp") or missing
    phase = quote.get("market_phase") or missing
    displayed_price = quote.get("price") if quote.get("currency") == "USD" else None
    quote_price = f"USD {displayed_price:.2f}" if displayed_price is not None else missing
    lines.append(f"- {label('报价来源 / 阶段 / 原始时间 / 价格', 'Quote source / phase / provider time / price', '시세 출처 / 단계 / 제공 시각 / 가격')} · "
                 f"{provider} / {phase} / {stamp} / {quote_price}")
    reported_delay = quote.get("reported_delay_minutes")
    observed_age = quote.get("observed_age_seconds")
    lines.append(f"- {label('声明延迟（分钟） / 观测行情年龄（秒）', 'Declared delay (minutes) / observed quote age (seconds)', '공시 지연 (분) / 관측 시세 경과 (초)')} · "
                 f"{missing if reported_delay is None else reported_delay} / {missing if observed_age is None else round(observed_age)}")
    if quote.get("score_status") == "withheld":
        lines.append(f"- {label('评分暂停（50 为兼容占位）', 'Score withheld (50 is a compatibility placeholder)', '점수 보류 (50은 호환용 값)')}")
    lines.append(f"- {label('日线与盘中 K 线数', 'Daily and intraday bar counts', '일봉 및 장중 봉 수')} · "
                 + " / ".join(f"{interval}: {len(item['rows'])}" for interval, item in record["series"].items()))
    lines.append(f"- {label('完整一年日线', 'Complete year of daily bars', '완전한 1년 일봉')} · "
                 + {True: label("是", "Yes", "예"), False: label("缺少交易日", "Missing sessions", "거래일 누락")}.get(
                     daily["complete_last_year"], missing,
                 ))
    lines.append(f"- {label('指标日线截止日', 'Indicator daily cutoff', '지표 일봉 기준일')} · "
                 f"{record['daily_indicators_date'] or missing}")
    reference_kind = (
        label("已核验报价", "Verified quote", "확인된 시세")
        if record["levels_reference_kind"] == "verified_quote" else
        label("最后完整日线收盘", "Last complete daily close", "마지막 완전 일봉 종가")
    )
    lines.append(f"- {label('支撑与压力参考口径', 'Support/resistance reference', '지지 및 저항 기준')} · {reference_kind}")
    price_keys = ("reference_price", "ma5", "ma10", "ma20", "ma60", "ma120", "ma200", "ema12", "ema26",
                  "macd", "macd_signal", "macd_histogram", "atr14", "bollinger_mid", "bollinger_upper",
                  "bollinger_lower", "support", "resistance")
    for name in (*price_keys, "rsi14", "adx14", "volatility20_annualized", "volume", "volume_ratio20"):
        value = stats.get(name)
        display = missing if value is None else f"{'USD ' if name in price_keys else ''}{value:.4f}"
        if name == "volume_ratio20" and value is not None:
            display += f" · {volume_label(value, language)}"
        lines.append(f"- {name} · {display}")
    vwap = record["vwap"]
    vwap_text = f"USD {vwap['value']:.4f} ({vwap['as_of']})" if vwap is not None else missing
    lines.append(f"- {label('VWAP（5 分钟 K 线估算）', 'VWAP (5-minute bar estimate)', 'VWAP (5분봉 추정치)')} · {vwap_text}")
    return lines


def _write_atomic(path, emit):
    staged = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as file:
            staged = Path(file.name)
            emit(file)
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def save_market_sidecars(path, results):
    records = [result.us_market_data for result in results if getattr(result, "us_market_data", None)]
    if not records:
        return
    path = Path(path)
    _write_atomic(path.with_suffix(".market.json"), lambda file: json.dump(
        {"schema_version": 1, "formulas": FORMULAS, "stocks": records}, file, ensure_ascii=False, allow_nan=False,
    ))

    def emit_csv(file):
        columns = ("code", "source", "currency", "interval", "market_phase", "session_date",
                   "timestamp", "bar_end", *OHLCV, "adj_close", "split_ratio", "atr14", "gap_pct")
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for record in records:
            for interval, series in record["series"].items():
                for row in series["rows"]:
                    writer.writerow({**row, "code": record["code"], "source": record["source"],
                                     "currency": record["currency"], "interval": interval})

    _write_atomic(path.with_suffix(".ohlcv.csv"), emit_csv)
