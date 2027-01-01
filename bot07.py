"""BTC hourly channel breakout, frozen V1. Only completed minute closes are used."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit new targets on observed xx:59 bars, with independent January starts."""
    close = bars.close.loc[bars.index.minute == 59].astype(float)
    upper = close.rolling('5D', closed='left', min_periods=96).max()
    lower = close.rolling('2D', closed='left', min_periods=38).min()

    # Realized hourly volatility from actual adjacent observations only.
    adjacent = close.index.to_series().diff() == pd.Timedelta(hours=1)
    ret = np.log(close).diff().where(adjacent)
    daily_vol = ret.rolling('20D', min_periods=384).std() * np.sqrt(24)
    weight = (0.025 / daily_vol.clip(lower=1e-8)).clip(upper=1.)

    changes = {}
    year = due = None
    long = pending = False
    for t, enter, leave, w in zip(close.index, close > upper, close < lower, weight):
        if t.year != year:
            long = False
            year = t.year
            due = None
        # The previous order's execution minute is already in the past.
        if due is not None:
            if due in bars.index:
                long = pending
            due = None
        if t.month == 12 and t.day == 31 and t.hour == 23:
            continue  # would execute outside the annual run
        if not long and enter and np.isfinite(w) and w > 0:
            changes[t] = float(w)
            pending = True
        elif long and leave:
            changes[t] = 0.
            pending = False
        else:
            continue
        due = t + pd.Timedelta(minutes=2)
    return pd.Series(list(changes.values()), index=pd.DatetimeIndex(list(changes)), dtype=float)
