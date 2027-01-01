"""BTC spot trend, V1 trial 3. No training. Input times are UTC candle opens."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit sparse targets at observed six-hour boundaries. No macro or funding."""
    idx = bars.index
    if not len(idx):
        return pd.Series(index=pd.DatetimeIndex([]), dtype=float)
    # A missing minute never becomes a synthetic bar. Count only observed bars.
    labels = idx.floor('6h')
    groups = bars.close.groupby(labels)
    last = groups.last()
    stamps = pd.Series(idx, index=idx).groupby(labels).last()
    valid = (groups.size() >= 300) & stamps.eq(last.index + pd.Timedelta(minutes=359))
    log = np.log(last)
    squares = log.diff().pow(2)
    strength = (log.diff(28) / squares.rolling(28).sum().pow(0.5)).round(10)
    vol = (squares.rolling(56).sum().pow(0.5) / np.sqrt(14)).round(10)
    signals = pd.DataFrame(dict(time=stamps, strength=strength, vol=vol))
    targets = {}
    year = None
    pending = None
    direction = 0
    for t, z, v in signals[valid].itertuples(index=False, name=None):
        if t.year != year:
            direction, pending, year = 0, None, t.year
        if t.month == 12 and t.day == 31 and t.hour == 23:
            # Fills would fall beyond the annual simulation boundary.
            continue
        if pending is not None:
            # Previous target could expire. This lookup is always in the past.
            due, requested = pending
            if due in idx:
                direction = requested
            pending = None
        if not (v > 0 and np.isfinite(z)):
            continue
        desired = direction
        if direction * z < -0.15:
            desired = 0
        if abs(z) >= 0.6:
            desired = 1 if z > 0 else -1
        if direction != desired:
            limit = 0.85 if desired > 0 else 0.35
            targets[t] = round(desired * limit * min(1., 0.025 / v), 6)
            pending = (t + pd.Timedelta(minutes=2), desired)
    return pd.Series(list(targets.values()), index=pd.DatetimeIndex(list(targets)), dtype=float)
