"""Deterministic indicators on provider-native, complete US daily sessions."""

import math

import pandas as pd


MA_WINDOWS = (5, 10, 20, 60, 120, 200)
FORMULAS = {
    "ma": "arithmetic mean of closes over N sessions",
    "ema": "SMA seed, then alpha=2/(N+1)",
    "rsi14": "100 - 100/(1+Wilder14 gains / Wilder14 losses); flat=50",
    "macd": "EMA12-EMA26; signal=EMA9(MACD); histogram=MACD-signal",
    "atr14": "Wilder14 of max(high-low, abs(high-prev_close), abs(low-prev_close))",
    "bollinger": "SMA20 +/- 2 population standard deviations of close",
    "adx14": "Wilder14 of DX; DX=100*abs(+DI - -DI)/(+DI + -DI); DI based on Wilder14 DM and TR",
    "volatility20_annualized": "sample standard deviation of 20 log close returns times sqrt(252), decimal",
    "volume_ratio20": "latest completed daily volume / mean of 20 preceding completed daily volumes",
    "vwap5m": "sum(((high+low+close)/3)*volume)/sum(volume), contiguous complete regular-session 5m bars",
    "levels": "nearest of last 20 session lows below and highs above the reference price",
    "gap_pct": "100*(open/previous contiguous session close - 1)",
}


def _smooth(series, length, alpha):
    """Use the first complete arithmetic window as seed, including leading NaNs."""
    seed = series.rolling(length, min_periods=length).mean().first_valid_index()
    if seed is None:
        return pd.Series(float("nan"), index=series.index)
    tail = series.loc[seed:].copy()
    tail.iloc[0] = series.rolling(length, min_periods=length).mean().loc[seed]
    return tail.ewm(alpha=alpha, adjust=False).mean().reindex(series.index)


def _ema(series, length):
    return _smooth(series, length, 2 / (length + 1))


def _wilder(series, length=14):
    return _smooth(series, length, 1 / length)


def _indicators(frame):
    close, high, low, volume = (frame[key] for key in ("close", "high", "low", "volume"))
    out = pd.DataFrame(index=frame.index)
    for n in MA_WINDOWS:
        out[f"ma{n}"] = close.rolling(n).mean()
    out["ema12"] = _ema(close, 12)
    out["ema26"] = _ema(close, 26)
    delta = close.diff()
    gain, loss = _wilder(delta.clip(lower=0)), _wilder(-delta.clip(upper=0))
    out["rsi14"] = (100 - 100 / (1 + gain / loss)).mask((gain == 0) & (loss == 0), 50)
    out["macd"] = out["ema12"] - out["ema26"]
    out["macd_signal"] = _ema(out["macd"], 9)
    out["macd_histogram"] = out["macd"] - out["macd_signal"]
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    out["atr14"] = _wilder(tr)
    band = close.rolling(20).std(ddof=0) * 2
    out["bollinger_mid"] = out["ma20"]
    out["bollinger_upper"] = out["ma20"] + band
    out["bollinger_lower"] = out["ma20"] - band
    up, down = high.diff(), -low.diff()
    plus = _wilder(up.where((up > down) & (up > 0), 0).where(up.notna()))
    minus = _wilder(down.where((down > up) & (down > 0), 0).where(down.notna()))
    directional_sum = plus + minus
    # Common ATR denominator cancels in DX. Keep the initial missing window.
    dx = (100 * (plus - minus).abs() / directional_sum).mask(directional_sum == 0, 0)
    out["adx14"] = _wilder(dx)
    out["volatility20_annualized"] = close.map(math.log).diff().rolling(20).std(ddof=1) * math.sqrt(252)
    out["volume"] = volume
    out["volume_ratio20"] = volume / volume.shift(1).rolling(20).mean().replace(0, float("nan"))
    out["gap_pct"] = (frame["open"] / prev - 1) * 100
    return out


def _number(value):
    return float(value) if pd.notna(value) and math.isfinite(value) else None


def calculate_daily(rows, sessions, reference=None):
    """Restart windows after a missing exchange session rather than smoothing across it."""
    if not rows or sessions is None:
        return {}, rows
    dates = {day: i for i, day in enumerate(sessions)}
    frame = pd.DataFrame(rows)
    sequence = frame["session_date"].map(dates)
    time_groups = (sequence.diff() != 1).cumsum()
    computed = pd.concat([_indicators(part) for _, part in frame.groupby(time_groups, sort=False)])
    for index, row in enumerate(rows):
        row.update(atr14=_number(computed.at[index, "atr14"]), gap_pct=_number(computed.at[index, "gap_pct"]))
    last = {key: _number(value) for key, value in computed.iloc[-1].items()}
    recent = frame.groupby(time_groups, sort=False).get_group(time_groups.iloc[-1]).tail(20)
    reference = reference if reference is not None else float(frame.iloc[-1]["close"])
    lows = recent.loc[recent["low"] < reference, "low"]
    highs = recent.loc[recent["high"] > reference, "high"]
    last["support"] = _number(lows.max()) if len(recent) == 20 else None
    last["resistance"] = _number(highs.min()) if len(recent) == 20 else None
    last["reference_price"] = reference
    return last, rows


def volume_label(ratio, language="zh"):
    if ratio is None:
        return {"en": "Unavailable", "ko": "정보 없음"}.get(language, "缺失")
    if ratio < 0.8:
        return {"en": "Below average", "ko": "평균 미만"}.get(language, "缩量")
    if ratio < 1.2:
        return {"en": "Normal", "ko": "정상"}.get(language, "正常")
    return {"en": "Above average", "ko": "평균 초과"}.get(language, "放量")
