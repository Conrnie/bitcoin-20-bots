"""BTC 14-day volatility-normalized trend. No fitted state or external data."""
import numpy as np
import pandas as pd


def _scores(close):
    # Right edge of each observed hourly bucket, labelled by the decision
    # candle's open. Empty hours and their adjacent differences remain NaN.
    hourly = close.resample("h").last()
    hourly.index = hourly.index + pd.Timedelta(minutes=59)
    # Development inputs were aggregated separately each year. Omit the
    # cross-year return but retain trailing history for the January signal.
    r = np.log(hourly).groupby(hourly.index.year).diff()
    squares = r.pow(2).rolling(336, min_periods=302)
    score = r.rolling(336, min_periods=302).sum() / np.sqrt(squares.sum())
    annual_vol = np.sqrt(squares.mean() * 8760)
    return pd.DataFrame({"score": score, "vol": annual_vol})


def orders(bars, macro):
    """Emit target changes indexed by the open minute of each signal bar."""
    if bars.empty:
        return pd.Series(index=pd.DatetimeIndex([]), dtype=float)
    grid = _scores(bars["close"])
    grid = grid.loc[grid.index.hour % 6 == 5]
    # Require the actual :59 candle, including on a truncated prefix.
    grid = grid.loc[grid.index.intersection(bars.index)].dropna()
    delay = pd.Timedelta(minutes=2)
    times, targets = [], []
    year = pending = None
    target = held = 0.0
    for t, score, vol in grid.itertuples(name=None):
        if year != t.year:
            year = t.year
            pending = None
            target = held = 0.0
        # Resolve only the previous order, at least six hours old. If it
        # expired, retry the outstanding target unless the signal reversed.
        if pending is not None:
            if pending in bars.index:
                held = target
            pending = None
        if (t + delay).year != year:
            continue
        if target * score <= 0.0:
            target = 0.0
        if target == 0.0:
            size = min(1.0, 0.50 / max(vol, 1.e-6))
            if score >= 1.0:
                target = 0.90 * size
            elif score <= -1.0:
                target = -0.55 * size
        if held != target:
            times.append(t)
            targets.append(target)
            pending = t + delay
    return pd.Series(targets, index=pd.DatetimeIndex(times), dtype=float)
