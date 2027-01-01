"""V1 #3. BTC 6-hour risk-scaled trend with hysteresis; no external state."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit target changes for all supplied years, resetting flat in January."""
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    if bars.empty:
        return empty

    # A decision is stamped with the opening minute of the last candle
    # in a complete UTC six-hour window. Never bridge a missing window.
    acc = bars.resample("6h", origin="epoch").agg(
        close=("close", "last"), n=("close", "size"), volume=("volume", "sum")
    )
    acc.index += pd.Timedelta(minutes=359)
    complete = acc.n.eq(360) & acc.volume.gt(0)
    r = np.log(acc.close.where(complete)).diff()
    # Match the research pipeline: the first six-hour return of each
    # calendar fold is undefined. Retain all other historical EWM state.
    r = r.where(~((acc.index.month == 1) & (acc.index.day == 1) & (acc.index.hour == 5)))

    def variance(days):
        return (r*r).ewm(
            halflife=4*days, min_periods=40, adjust=True
        ).mean().shift()

    z = (r/variance(14).pow(.5).clip(lower=.001)).clip(-3, 3)
    alpha = 1 - .5**(1/28)
    score = (z.ewm(alpha=alpha, min_periods=28, adjust=True)
             .mean().where(z.notna()) * np.sqrt((2-alpha)/alpha))
    risk = 2*np.sqrt(variance(4).combine(variance(21), np.maximum))

    idx = bars.index
    delay = pd.Timedelta(minutes=2)
    result = {}
    current = 0
    year = pending = None
    for t, value, vol in zip(score.index, score.to_numpy(), risk.to_numpy()):
        if t > idx[-1]:
            break
        if t.year != year:
            current, year, pending = 0, t.year, None
        # Resolve the prior order only when its scheduled fill is in the past.
        if pending is not None:
            fill, sign = pending
            if fill in idx:
                current = sign
            pending = None
        if not np.isfinite(value) or not np.isfinite(vol) or t not in idx:
            continue
        if (t+delay).year != year:
            continue

        if value >= .75:
            desired = 1
        elif value <= -.75:
            desired = -1
        elif current*value <= 0:
            desired = 0
        else:
            desired = current
        if desired != current:
            cap = .85 if desired > 0 else .55
            result[t] = desired * min(cap, .015/max(vol, 1e-6))
            pending = (t+delay, desired)

    return pd.Series(list(result.values()), index=pd.DatetimeIndex(result.keys()),
                     dtype=float)
