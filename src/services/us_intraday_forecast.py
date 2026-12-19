"""Deterministic US intraday range forecasts and walk-forward validation.

The model is deliberately empirical: each forecast uses only completed daily
bars available before the forecast session.  LLM output is never an input.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd


WINDOWS = (60, 120, 252)
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
QUANTILE_KEYS = {0.10: "p10", 0.25: "p25", 0.50: "p50", 0.75: "p75", 0.90: "p90"}
MIN_BACKTEST_OBSERVATIONS = 20
MODEL_VERSION = "us_intraday_empirical_atr_v1_3_1"


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _quantiles(values: Sequence[float]) -> Dict[str, float]:
    series = pd.Series(list(values), dtype="float64")
    return {
        QUANTILE_KEYS[quantile]: float(series.quantile(quantile, interpolation="linear"))
        for quantile in QUANTILES
    }


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    probability = successes / total
    denominator = 1 + z * z / total
    center = (probability + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(probability * (1 - probability) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, min(probability, center - radius)), min(1.0, max(probability, center + radius))


def _pinball(actual: float, predicted: float, quantile: float) -> float:
    error = actual - predicted
    return max(quantile * error, (quantile - 1) * error)


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _rmse(values: Sequence[float]) -> Optional[float]:
    return math.sqrt(sum(value * value for value in values) / len(values)) if values else None


def _prepare_daily_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    price_adjustment: str = "unknown",
    volume_adjustment: str = "unknown",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Return unique, ordered daily bars on a declared split basis.

    Provider-declared split-adjusted OHLCV is preserved as-is. Explicit split
    events are applied only when both price and volume are declared unadjusted.
    An unknown or mixed basis is never guessed. ``Adj Close`` is deliberately
    ignored because Yahoo includes dividend adjustments in that series.
    """
    prepared: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    for raw in rows or ():
        session = str(raw.get("session_date") or "").strip()
        try:
            session = datetime.strptime(session, "%Y-%m-%d").date().isoformat()
        except ValueError:
            warnings.append("invalid_session_dates_filtered")
            continue
        values = {key: _finite(raw.get(key)) for key in ("open", "high", "low", "close", "volume")}
        if not session or any(values[key] is None for key in ("open", "high", "low", "close", "volume")):
            warnings.append("invalid_daily_rows_filtered")
            continue
        if session in prepared:
            warnings.append("duplicate_sessions_filtered")
            continue
        if not (0 < values["low"] <= min(values["open"], values["close"]) <= max(values["open"], values["close"]) <= values["high"]):
            warnings.append("invalid_ohlc_rows_filtered")
            continue
        if values["volume"] < 0:
            warnings.append("invalid_volume_rows_filtered")
            continue
        split_ratio = _finite(raw.get("split_ratio")) or 0.0
        if split_ratio < 0:
            warnings.append("invalid_split_ratio_filtered")
            continue
        prepared[session] = {
            "session_date": session,
            "open": values["open"],
            "high": values["high"],
            "low": values["low"],
            "close": values["close"],
            "volume": values["volume"],
            "split_ratio": split_ratio,
            "raw_close": values["close"],
        }
    ordered = [prepared[key] for key in sorted(prepared)]
    adjustment_basis = (
        price_adjustment
        if price_adjustment == volume_adjustment and price_adjustment in {"split_adjusted", "unadjusted"}
        else "unknown"
    )
    has_split_events = any(row["split_ratio"] > 0 and row["split_ratio"] != 1 for row in ordered)
    if ordered and adjustment_basis == "unadjusted":
        cumulative_split = 1.0
        for row in reversed(ordered):
            factor = 1.0 / cumulative_split
            for key in ("open", "high", "low", "close"):
                row[key] *= factor
            row["volume"] /= factor
            row["adjustment_factor"] = factor
            if row["split_ratio"] > 0:
                cumulative_split *= row["split_ratio"]
        if not has_split_events:
            warnings.append("provider_split_events_unavailable_or_none")
        else:
            warnings.append("split_adjustment_applied")
    elif ordered and adjustment_basis == "split_adjusted":
        for row in ordered:
            row["adjustment_factor"] = 1.0
        warnings.append(
            "provider_split_adjusted_ohlcv_preserved"
            if has_split_events else "provider_split_adjusted_ohlcv"
        )
    elif ordered:
        for row in ordered:
            row["adjustment_factor"] = 1.0
        warnings.append("provider_ohlcv_adjustment_basis_unknown")
    return ordered, list(dict.fromkeys(warnings))


def _causal_atr14(rows: Sequence[Mapping[str, Any]]) -> List[Optional[float]]:
    true_ranges: List[float] = []
    for index, row in enumerate(rows):
        previous_close = rows[index - 1]["close"] if index else row["close"]
        true_ranges.append(max(
            row["high"] - row["low"],
            abs(row["high"] - previous_close),
            abs(row["low"] - previous_close),
        ))
    atr: List[Optional[float]] = [None] * len(rows)
    if len(true_ranges) < 14:
        return atr
    atr[13] = sum(true_ranges[:14]) / 14
    for index in range(14, len(rows)):
        atr[index] = (atr[index - 1] * 13 + true_ranges[index]) / 14
    return atr


def _samples(rows: Sequence[Mapping[str, Any]], atr: Sequence[Optional[float]]) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for index in range(1, len(rows)):
        previous_atr = atr[index - 1]
        previous_close = rows[index - 1]["close"]
        if previous_atr is None or previous_atr <= 0 or previous_close <= 0:
            continue
        samples.append({
            "row_index": index,
            "session_date": rows[index]["session_date"],
            "previous_session_date": rows[index - 1]["session_date"],
            "high_atr": (rows[index]["high"] - previous_close) / previous_atr,
            "low_atr": (rows[index]["low"] - previous_close) / previous_atr,
            "high_pct": (rows[index]["high"] / previous_close - 1) * 100,
            "low_pct": (rows[index]["low"] / previous_close - 1) * 100,
            "close_log_return": math.log(rows[index]["close"] / previous_close),
        })
    return samples


def _distribution(sample_rows: Sequence[Mapping[str, Any]], baseline: float, atr14: float) -> Dict[str, Any]:
    high_atr = [float(row["high_atr"]) for row in sample_rows]
    low_atr = [float(row["low_atr"]) for row in sample_rows]
    high_q_atr, low_q_atr = _quantiles(high_atr), _quantiles(low_atr)
    high_prices = {key: baseline + value * atr14 for key, value in high_q_atr.items()}
    low_prices = {key: baseline + value * atr14 for key, value in low_q_atr.items()}
    return {
        "sample_size": len(sample_rows),
        "training_start": sample_rows[0]["session_date"],
        "training_end": sample_rows[-1]["session_date"],
        "historical_volatility_annualized": (
            float(pd.Series([row["close_log_return"] for row in sample_rows]).std(ddof=1) * math.sqrt(252))
            if len(sample_rows) > 1 else None
        ),
        "high": {
            "quantiles": high_prices,
            "atr_multiple_quantiles": high_q_atr,
            "median": high_prices["p50"],
            "interval_50": [high_prices["p25"], high_prices["p75"]],
            "interval_80": [high_prices["p10"], high_prices["p90"]],
        },
        "low": {
            "quantiles": low_prices,
            "atr_multiple_quantiles": low_q_atr,
            "median": low_prices["p50"],
            "interval_50": [low_prices["p25"], low_prices["p75"]],
            "interval_80": [low_prices["p10"], low_prices["p90"]],
        },
    }


def _touch_probability(
    sample_rows: Sequence[Mapping[str, Any]], baseline: float, atr14: float, target: float,
) -> Dict[str, Any]:
    direction = "up" if target >= baseline else "down"
    threshold = (target - baseline) / atr14
    if direction == "up":
        successes = sum(float(row["high_atr"]) >= threshold for row in sample_rows)
    else:
        successes = sum(float(row["low_atr"]) <= threshold for row in sample_rows)
    total = len(sample_rows)
    lower, upper = _wilson(successes, total)
    return {
        "target_price": target,
        "direction": direction,
        "probability": successes / total if total else None,
        "confidence_interval_95": [lower, upper],
        "successes": successes,
        "sample_size": total,
        "method": "empirical_atr_excursion_with_wilson_interval",
    }


def _error_metrics(actual: Sequence[float], predicted: Sequence[float]) -> Dict[str, Optional[float]]:
    errors = [forecast - observed for observed, forecast in zip(actual, predicted)]
    absolute = [abs(value) for value in errors]
    percentage = [abs(error) / abs(observed) * 100 for observed, error in zip(actual, errors) if observed]
    return {"mae": _safe_mean(absolute), "rmse": _rmse(errors), "mape_pct": _safe_mean(percentage)}


def _backtest_window(
    rows: Sequence[Mapping[str, Any]], atr: Sequence[Optional[float]], samples: Sequence[Mapping[str, Any]], window: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    by_row_index = {int(sample["row_index"]): sample for sample in samples}
    observations: List[Dict[str, Any]] = []
    prior_samples: List[Mapping[str, Any]] = []
    for row_index in range(1, len(rows)):
        current_sample = by_row_index.get(row_index)
        if current_sample is None:
            continue
        if len(prior_samples) >= window and atr[row_index - 1] is not None and atr[row_index - 1] > 0:
            training = prior_samples[-window:]
            baseline = float(rows[row_index - 1]["close"])
            prior_atr = float(atr[row_index - 1])
            distribution = _distribution(training, baseline, prior_atr)
            high_q = distribution["high"]["quantiles"]
            low_q = distribution["low"]["quantiles"]
            up_probability = sum(float(item["high_atr"]) >= 1.0 for item in training) / window
            down_probability = sum(float(item["low_atr"]) <= -1.0 for item in training) / window
            actual_high, actual_low = float(rows[row_index]["high"]), float(rows[row_index]["low"])
            observations.append({
                "window": window,
                "forecast_date": rows[row_index]["session_date"],
                "training_start": training[0]["session_date"],
                "training_end": training[-1]["session_date"],
                "previous_close": baseline,
                "atr14": prior_atr,
                "actual_high": actual_high,
                "actual_low": actual_low,
                **{f"high_{key}": value for key, value in high_q.items()},
                **{f"low_{key}": value for key, value in low_q.items()},
                "baseline_close_high": baseline,
                "baseline_close_low": baseline,
                "baseline_atr_high": baseline + prior_atr,
                "baseline_atr_low": baseline - prior_atr,
                "up_one_atr_probability": up_probability,
                "up_one_atr_actual": int(actual_high >= baseline + prior_atr),
                "down_one_atr_probability": down_probability,
                "down_one_atr_actual": int(actual_low <= baseline - prior_atr),
            })
        prior_samples.append(current_sample)

    if len(observations) < MIN_BACKTEST_OBSERVATIONS:
        return {
            "status": "unavailable",
            "reason": "insufficient_out_of_sample_observations",
            "sample_size": len(observations),
            "minimum_required": MIN_BACKTEST_OBSERVATIONS,
            "leakage_check_passed": all(row["training_end"] < row["forecast_date"] for row in observations),
        }, observations

    def outcome_metrics(prefix: str) -> Dict[str, Any]:
        actual = [row[f"actual_{prefix}"] for row in observations]
        median = [row[f"{prefix}_p50"] for row in observations]
        pinball = {
            QUANTILE_KEYS[q]: _safe_mean([
                _pinball(row[f"actual_{prefix}"], row[f"{prefix}_{QUANTILE_KEYS[q]}"] , q)
                for row in observations
            ]) for q in QUANTILES
        }
        coverage_50 = _safe_mean([
            float(row[f"{prefix}_p25"] <= row[f"actual_{prefix}"] <= row[f"{prefix}_p75"])
            for row in observations
        ])
        coverage_80 = _safe_mean([
            float(row[f"{prefix}_p10"] <= row[f"actual_{prefix}"] <= row[f"{prefix}_p90"])
            for row in observations
        ])
        return {
            **_error_metrics(actual, median),
            "quantile_loss": pinball,
            "interval_50_coverage": coverage_50,
            "interval_50_average_width": _safe_mean([row[f"{prefix}_p75"] - row[f"{prefix}_p25"] for row in observations]),
            "interval_80_coverage": coverage_80,
            "interval_80_average_width": _safe_mean([row[f"{prefix}_p90"] - row[f"{prefix}_p10"] for row in observations]),
        }

    brier_up = _safe_mean([(row["up_one_atr_probability"] - row["up_one_atr_actual"]) ** 2 for row in observations])
    brier_down = _safe_mean([(row["down_one_atr_probability"] - row["down_one_atr_actual"]) ** 2 for row in observations])
    return {
        "status": "available",
        "method": "rolling_walk_forward",
        "sample_size": len(observations),
        "first_forecast_date": observations[0]["forecast_date"],
        "last_forecast_date": observations[-1]["forecast_date"],
        "leakage_check_passed": all(row["training_end"] < row["forecast_date"] for row in observations),
        "high": outcome_metrics("high"),
        "low": outcome_metrics("low"),
        "touch_probability_calibration": {
            "event_definition": "one_prior_atr_excursion_from_previous_close",
            "up_brier_score": brier_up,
            "down_brier_score": brier_down,
        },
        "baselines": {
            "previous_close": {
                "high": _error_metrics([row["actual_high"] for row in observations], [row["baseline_close_high"] for row in observations]),
                "low": _error_metrics([row["actual_low"] for row in observations], [row["baseline_close_low"] for row in observations]),
            },
            "one_atr": {
                "high": _error_metrics([row["actual_high"] for row in observations], [row["baseline_atr_high"] for row in observations]),
                "low": _error_metrics([row["actual_low"] for row in observations], [row["baseline_atr_low"] for row in observations]),
            },
        },
    }, observations


def build_us_intraday_forecast(
    market_data: Mapping[str, Any],
    *,
    forecast_date: Optional[str] = None,
    target_prices: Optional[Sequence[float]] = None,
    generated_at: Optional[str] = None,
    premarket_price: Optional[float] = None,
    premarket_history: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build all fixed-window forecasts and walk-forward backtests.

    ``premarket_price`` never changes the model unless matching historical
    point-in-time observations are supplied.  The production pipeline currently
    lacks that historical dataset, so it explicitly stays on the close baseline.
    """
    generated_at = generated_at or datetime.now(timezone.utc).isoformat()
    forecast_date = forecast_date or market_data.get("forecast_date")
    series = ((market_data or {}).get("series") or {}).get("1d") or {}
    rows, warnings = _prepare_daily_rows(
        series.get("rows") or (),
        price_adjustment=str(series.get("price_adjustment") or "unknown"),
        volume_adjustment=str(series.get("volume_adjustment") or "unknown"),
    )
    base = {
        "schema_version": 1,
        "model_version": MODEL_VERSION,
        "code": market_data.get("code"),
        "forecast_date": forecast_date,
        "generated_at": generated_at,
        "market_data_as_of": market_data.get("as_of"),
        "source": market_data.get("source"),
        "currency": "USD",
        "timezone": market_data.get("timezone") or "America/New_York",
        "price_basis": market_data.get("price_basis") or "provider_ohlcv_adjustment_basis_unknown",
        "quote_quality": {
            key: (market_data.get("quote") or {}).get(key)
            for key in ("status", "provider", "reported_delay_minutes", "observed_age_seconds", "provider_timestamp")
        },
        "windows": list(WINDOWS),
        "warnings": warnings,
        "limitations": [
            "major_events_are_not_model_features; review_the_auditable_news_section",
            "empirical_distributions_do_not_guarantee_future_prices",
        ],
    }
    if not forecast_date:
        return {**base, "status": "unavailable", "reason": "forecast_session_unverified", "forecasts": {}, "backtests": {}}
    if "provider_ohlcv_adjustment_basis_unknown" in warnings:
        return {
            **base,
            "status": "unavailable",
            "reason": "provider_ohlcv_adjustment_basis_unknown",
            "forecasts": {},
            "backtests": {},
        }
    if not rows or market_data.get("daily_indicators_date") != rows[-1]["session_date"]:
        return {**base, "status": "unavailable", "reason": "daily_data_missing_stale_or_not_cut_off", "forecasts": {}, "backtests": {}}
    if any(
        abs(math.log(rows[index]["close"] / rows[index - 1]["close"])) > math.log(1.8)
        for index in range(1, len(rows))
    ):
        return {
            **base,
            "status": "unavailable",
            "reason": "possible_unadjusted_corporate_action_or_abnormal_price_jump",
            "forecasts": {},
            "backtests": {},
        }

    atr = _causal_atr14(rows)
    sample_rows = _samples(rows, atr)
    current_atr = atr[-1]
    if current_atr is None or current_atr <= 0:
        return {**base, "status": "unavailable", "reason": "atr14_unavailable", "forecasts": {}, "backtests": {}}
    baseline = float(rows[-1]["close"])
    base.update({
        "status": "available",
        "previous_close": baseline,
        "previous_session_date": rows[-1]["session_date"],
        "atr14": current_atr,
        "historical_volatility_20_annualized": ((market_data.get("indicators") or {}).get("volatility20_annualized")),
        "premarket": {
            "price": _finite(premarket_price),
            "used": False,
            "reason": "matching_point_in_time_history_unavailable",
            "historical_sample_size": len(premarket_history or ()),
        },
    })
    # Reserved contract for a future point-in-time conditional model.  Merely
    # having today's premarket quote must never leak into an unvalidated model.
    if premarket_price is not None:
        base["limitations"].append("premarket_quote_disclosed_but_not_used_without_matching_historical_snapshots")

    forecasts: Dict[str, Any] = {}
    backtests: Dict[str, Any] = {}
    backtest_rows: List[Dict[str, Any]] = []
    for window in WINDOWS:
        if len(sample_rows) < window:
            forecasts[str(window)] = {
                "status": "unavailable", "reason": "insufficient_training_samples",
                "sample_size": len(sample_rows), "minimum_required": window,
            }
        else:
            training = sample_rows[-window:]
            distribution = _distribution(training, baseline, current_atr)
            targets = [_finite(value) for value in (target_prices or ())]
            if not any(value is not None for value in targets):
                targets = [distribution["low"]["median"], baseline - current_atr, baseline + current_atr, distribution["high"]["median"]]
            distribution.update({
                "status": "available",
                "touch_probabilities": [
                    _touch_probability(training, baseline, current_atr, float(target))
                    for target in dict.fromkeys(value for value in targets if value is not None and value > 0)
                ],
            })
            forecasts[str(window)] = distribution
        summary, observations = _backtest_window(rows, atr, sample_rows, window)
        backtests[str(window)] = summary
        backtest_rows.extend(observations)

    available = [window for window in WINDOWS if forecasts[str(window)].get("status") == "available"]
    if not available:
        base.update(status="unavailable", reason="insufficient_training_samples")
        base["forecast_confidence"] = {
            "status": "unvalidated", "reason": "insufficient_training_or_backtest_samples",
        }
    else:
        # Predeclared availability policy, never selected by test performance.
        base["primary_window"] = max(available)
        if max(available) != 252:
            base["limitations"].append("primary_window_reduced_because_252_sessions_are_unavailable")
        validation = backtests[str(base["primary_window"])]
        base["forecast_confidence"] = {
            "status": "historically_validated" if validation.get("status") == "available" else "unvalidated",
            "level": "limited_empirical",
            "basis": "fixed_window_walk_forward_backtest_not_parameter_selection",
            "out_of_sample_size": validation.get("sample_size", 0),
        }
    base["forecasts"] = forecasts
    base["backtests"] = backtests
    base["backtest_rows"] = backtest_rows
    return base


def _write_atomic(path: Path, emit) -> None:
    pending = None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            emit(stream)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def save_forecast_sidecars(markdown_path: str, results: Sequence[Any]) -> None:
    forecasts = [getattr(result, "us_price_forecast", None) for result in results]
    forecasts = [forecast for forecast in forecasts if isinstance(forecast, Mapping)]
    if not forecasts:
        return
    path = Path(markdown_path)
    json_path = path.with_suffix(".forecast.json")

    def json_payload(forecast: Mapping[str, Any]) -> Dict[str, Any]:
        return {key: value for key, value in forecast.items() if key != "backtest_rows"}

    _write_atomic(json_path, lambda stream: json.dump(
        {"schema_version": 1, "stocks": [json_payload(item) for item in forecasts]},
        stream, ensure_ascii=False, indent=2, allow_nan=False,
    ))

    csv_path = path.with_suffix(".forecast_backtest.csv")
    rows = [
        {"code": forecast.get("code"), **row}
        for forecast in forecasts for row in forecast.get("backtest_rows", ())
    ]
    if not rows:
        return

    def emit_csv(stream) -> None:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    _write_atomic(csv_path, emit_csv)


def forecast_report_lines(forecast: Optional[Mapping[str, Any]], language: str = "zh") -> List[str]:
    if not forecast:
        return []
    english = language == "en"
    title = "US intraday price forecast (deterministic, USD)" if english else "美股日内价格预测（确定性量化，USD）"
    lines = ["", f"## {title}", ""]
    lines.append(f"- {'Symbol / forecast date' if english else '股票代码 / 交易日期'} · {forecast.get('code')} / {forecast.get('forecast_date') or 'N/A'}")
    lines.append(f"- {'Generated / market data time / source' if english else '报告生成时间 / 行情数据时间 / 来源'} · {forecast.get('generated_at')} / {forecast.get('market_data_as_of')} / {forecast.get('source')}")
    quote_quality = forecast.get("quote_quality") or {}
    lines.append(f"- {'Quote status / declared delay / observed age' if english else '行情状态 / 声明延迟 / 观测年龄'} · "
                 f"{quote_quality.get('status') or 'N/A'} / {quote_quality.get('reported_delay_minutes')} min / "
                 f"{quote_quality.get('observed_age_seconds')} sec")
    if forecast.get("status") != "available":
        lines.append(f"- {'Forecast unavailable' if english else '预测不可用'} · {forecast.get('reason')}")
        return lines
    lines.append(f"- {'Previous close / ATR14 / premarket' if english else '前收盘价 / ATR14 / 盘前价格'} · USD {forecast['previous_close']:.4f} / USD {forecast['atr14']:.4f} / "
                 f"{forecast.get('premarket', {}).get('price') if forecast.get('premarket', {}).get('price') is not None else 'N/A'}")
    lines.append(f"- {'Completed daily data through' if english else '已完成日线截止日'} · {forecast.get('previous_session_date')}")
    lines.append(f"- {'Premarket conditioning' if english else '盘前条件预测'} · "
                 f"{'used' if forecast.get('premarket', {}).get('used') else forecast.get('premarket', {}).get('reason')}")
    confidence = forecast.get("forecast_confidence") or {}
    lines.append(f"- {'Forecast confidence' if english else '预测可信度'} · {confidence.get('status', 'unvalidated')} / "
                 f"{confidence.get('level', 'N/A')} / OOS N={confidence.get('out_of_sample_size', 0)}")
    lines.extend(("", "| Window | Side | Ann. volatility | P10 | P25 | P50 | P75 | P90 |", "|---:|---|---:|---:|---:|---:|---:|---:|"))
    for window in WINDOWS:
        item = (forecast.get("forecasts") or {}).get(str(window), {})
        if item.get("status") != "available":
            lines.append(f"| {window} | N/A | N/A | {item.get('reason')} | N/A | N/A | N/A | N/A |")
            continue
        for side in ("high", "low"):
            q = item[side]["quantiles"]
            lines.append(f"| {window} | {side} | {item['historical_volatility_annualized']:.2%} | {q['p10']:.4f} | {q['p25']:.4f} | {q['p50']:.4f} | {q['p75']:.4f} | {q['p90']:.4f} |")
    primary = str(forecast.get("primary_window"))
    primary_item = (forecast.get("forecasts") or {}).get(primary, {})
    if primary_item.get("status") == "available":
        lines.extend(("", f"### {'Primary window' if english else '主展示窗口'} · {primary} sessions", ""))
        for side in ("high", "low"):
            item = primary_item[side]
            lines.append(f"- {side} · median USD {item['median']:.4f} · 50% [{item['interval_50'][0]:.4f}, {item['interval_50'][1]:.4f}] · 80% [{item['interval_80'][0]:.4f}, {item['interval_80'][1]:.4f}]")
        lines.append("")
        lines.append("| Target | Direction | Probability | 95% uncertainty | N |")
        lines.append("|---:|---|---:|---:|---:|")
        for item in primary_item.get("touch_probabilities", ()):
            interval = item["confidence_interval_95"]
            lines.append(f"| {item['target_price']:.4f} | {item['direction']} | {item['probability']:.1%} | [{interval[0]:.1%}, {interval[1]:.1%}] | {item['sample_size']} |")
    lines.extend(("", f"### {'Walk-forward backtest' if english else '滚动样本外回测'}", ""))
    lines.append("| Window | N | High MAE/RMSE/MAPE | Low MAE/RMSE/MAPE | 50%/80% coverage (H/L) | Brier up/down |")
    lines.append("|---:|---:|---|---|---|---|")
    for window in WINDOWS:
        item = (forecast.get("backtests") or {}).get(str(window), {})
        if item.get("status") != "available":
            lines.append(f"| {window} | {item.get('sample_size', 0)} | {item.get('reason')} | N/A | N/A | N/A |")
            continue
        high, low, calibration = item["high"], item["low"], item["touch_probability_calibration"]
        lines.append(
            f"| {window} | {item['sample_size']} | {high['mae']:.4f}/{high['rmse']:.4f}/{high['mape_pct']:.2f}% | "
            f"{low['mae']:.4f}/{low['rmse']:.4f}/{low['mape_pct']:.2f}% | "
            f"{high['interval_50_coverage']:.1%}/{high['interval_80_coverage']:.1%} · {low['interval_50_coverage']:.1%}/{low['interval_80_coverage']:.1%} | "
            f"{calibration['up_brier_score']:.4f}/{calibration['down_brier_score']:.4f} |"
        )
    lines.extend(("", "| Window | P50 pinball H/L | 50% width H/L | 80% width H/L | Prev-close MAE H/L | One-ATR MAE H/L |", "|---:|---|---|---|---|---|"))
    for window in WINDOWS:
        item = (forecast.get("backtests") or {}).get(str(window), {})
        if item.get("status") != "available":
            lines.append(f"| {window} | N/A | N/A | N/A | N/A | N/A |")
            continue
        high, low = item["high"], item["low"]
        previous = item["baselines"]["previous_close"]
        one_atr = item["baselines"]["one_atr"]
        lines.append(
            f"| {window} | {high['quantile_loss']['p50']:.4f}/{low['quantile_loss']['p50']:.4f} | "
            f"{high['interval_50_average_width']:.4f}/{low['interval_50_average_width']:.4f} | "
            f"{high['interval_80_average_width']:.4f}/{low['interval_80_average_width']:.4f} | "
            f"{previous['high']['mae']:.4f}/{previous['low']['mae']:.4f} | "
            f"{one_atr['high']['mae']:.4f}/{one_atr['low']['mae']:.4f} |"
        )
    limitations = list(forecast.get("limitations") or ()) + list(forecast.get("warnings") or ())
    if limitations:
        lines.extend(("", f"**{'Data and model limitations' if english else '数据与模型局限'}**:"))
        lines.extend(f"- {item}" for item in dict.fromkeys(limitations))
    lines.append("- Quantiles and probabilities are empirical historical estimates, not guaranteed prices or investment instructions.")
    return lines
