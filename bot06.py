"""BTC-only channel breakout with slow EMA confirmation, trial C22.

Uses observed four-hour endpoints. Returns events for the entire input history;
slice to the evaluation year for annual simulation. State resets each January,
while trailing price features retain prior context. No fitted model or I/O.
"""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit new target weights on observed minute stamps only."""
    t = bars.index
    endpoints = (t.minute == 59) & (t.hour % 4 == 3)
    x = np.log(bars["close"].loc[endpoints])
    # Spans count observations, never fabricated candles. A gap does not
    # produce a multi-hour return masquerading as a four-hour return.
    lag = x.reindex(x.index - pd.Timedelta(hours=4)).set_axis(x.index)
    sigma = (x - lag).ewm(span=84, adjust=False, min_periods=42).std()
    size = (0.25 / (sigma * np.sqrt(365 * 6))).clip(upper=0.80)
    fast = x.ewm(span=36, adjust=False, min_periods=36).mean()
    slow = x.ewm(span=180, adjust=False, min_periods=180).mean()
    direction = np.sign(fast - slow)
    prior = x.shift(1).rolling(18)
    breaks = (x > prior.max()).astype(int) - (x < prior.min()).astype(int)

    year = None
    emitted = []
    targets = []
    delay = pd.Timedelta(minutes=2)
    for stamp, trend, br, weight in zip(x.index, direction, breaks, size):
        if year != stamp.year:
            year = stamp.year
            side = 0
            pending = None
        # The previous decision was at least four hours ago. Its fill minute
        # is already observable. Restore the old side if that candle was absent.
        if pending is not None:
            if pending not in t:
                side = old_side
            pending = None
        if not (np.isfinite(trend) and np.isfinite(weight)):
            continue
        desired = side
        if side != trend or br == -side:
            desired = 0
        if br != 0 and br == trend:
            desired = br
        if desired != side:
            emitted.append(stamp)
            targets.append(weight if desired > 0 else -0.5 * weight if desired < 0 else 0.0)
            old_side = side
            side = desired
            pending = stamp + delay
    return pd.Series(targets, index=pd.DatetimeIndex(emitted), dtype=float)
