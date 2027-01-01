"""BTC long/flat, multi-horizon momentum, annual reset. Fixed V1 specification."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit sparse changes on observed 6h endpoints, using UTC-naive candles."""
    if bars.empty:
        return pd.Series(index=pd.DatetimeIndex([]), dtype=float)

    # Last minute of each UTC six-hour bin. Missing endpoints stay missing.
    ix = bars.index
    grid = pd.date_range(ix[0].normalize() + pd.Timedelta(minutes=359),
                         ix[-1], freq='6h')
    prices = np.log(bars.close.reindex(grid))
    daily_vol = prices.diff().rolling(80, min_periods=72).std() * 2
    strength = sum(prices.diff(days * 4) / (daily_vol * np.sqrt(days))
                   for days in (10, 20, 40)) / 3

    delay = pd.Timedelta(minutes=2)
    hold = pd.Timedelta(days=3)
    changes = {}
    year = None
    opened = None
    pending = None
    for t, score, sigma in zip(grid, strength, daily_vol):
        if t.year != year:
            opened = pending = None
            year = t.year

        # Resolve the prior order only at the next checkpoint. Its scheduled
        # fill is already in the past. Retry failed exits at observed endpoints.
        if pending is not None:
            fill, target = pending
            if fill in ix:
                opened = fill if target > 0 else None
            pending = None
        if t not in ix:
            continue

        if opened is not None:
            if t + delay < opened + hold:
                continue
            target = 0.0
        elif score >= 0.5 and sigma > 0:
            target = min(1.0, 0.015 / sigma)
        else:
            continue
        changes[t] = target
        pending = t + delay, target

    return pd.Series(list(changes.values()), index=pd.DatetimeIndex(list(changes)),
                     dtype=float)
