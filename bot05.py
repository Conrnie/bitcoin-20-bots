"""BTC close-channel trend following. UTC minute data. No fitted state."""

import numpy as np
import pandas as pd


def _year(close, observed):
    # The current close is excluded from all channel bounds.
    x = np.log(close)
    entry = x.rolling('10D', closed='left', min_periods=54)
    exit_ = x.rolling('5D', closed='left', min_periods=27)
    go = (x > entry.max()).astype(int) - (x < entry.min()).astype(int)
    out = (x > exit_.max()).astype(int) - (x < exit_.min()).astype(int)
    # RMS 4-hour log return, annual reset, scaled to one day.
    variance = x.diff().pow(2).ewm(halflife=60, adjust=True, min_periods=18).mean()
    vol = np.sqrt(6 * variance)
    info = pd.DataFrame({'go': go, 'out': out, 'vol': vol})
    side = pending = 0
    due = None
    lag = pd.Timedelta(minutes=2)
    for t, signal, opposite, risk in info.itertuples(name=None):
        # The next decision is at least 4h later. Only now is the existence
        # of the preceding order's fill minute consulted.
        if due is not None:
            if due in observed:
                side = pending
            due = None
        if not np.isfinite(risk) or risk <= 0:
            continue
        target = signal or (0 if side * opposite < 0 else side)
        if target != side:
            weight = target * min(.90 if target > 0 else .60, .0225 / risk)
            yield t, weight
            pending, due = target, t + lag


def orders(bars, macro):
    """Emit only explicit target changes indexed by observed candle opens."""
    idx = bars.index
    endpoints = (idx.hour % 4 == 3) & (idx.minute == 59)
    sample = bars.loc[endpoints, 'close']
    decisions = []
    for _, close in sample.groupby(sample.index.year, sort=True):
        decisions.extend(_year(close, idx))
    times = pd.DatetimeIndex([t for t, _ in decisions])
    return pd.Series([w for _, w in decisions], index=times, dtype=float)
