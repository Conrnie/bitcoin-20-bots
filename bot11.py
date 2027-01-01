"""BTC channel breakout with a slower price filter and smaller short risk.

Use sorted, unique UTC minute opens. The ledger starts flat each January.
"""
import numpy as np
import pandas as pd


def _blocks(bars):
    g = bars.resample("6h", closed="left", label="left")
    f = g.agg({"high": "max", "low": "min"})
    f.index = f.index + pd.Timedelta(minutes=359)
    f["close"] = bars.close.reindex(f.index)
    incomplete = (g.size().to_numpy() < 330) | f.close.isna()
    f.loc[incomplete, :] = np.nan
    return f


def orders(bars, macro):
    """Explicit targets at 6-hour closes. Does not read macro or funding."""
    if bars.empty:
        return pd.Series(index=pd.DatetimeIndex([]), dtype=float)
    f = _blocks(bars)
    c = f.close
    vol = np.log(c).diff().rolling(80, min_periods=72).std() * 2.0
    size = (0.016 / vol).clip(upper=0.90)
    average = c.rolling(240, min_periods=216).mean()
    prior_high, prior_low = f.high.shift(), f.low.shift()
    buy = (c > prior_high.rolling(24, min_periods=22).max()) & (c > average)
    sell = (c < prior_low.rolling(24, min_periods=22).min()) & (c < average)
    close_long = c < prior_low.rolling(12, min_periods=11).min()
    close_short = c > prior_high.rolling(12, min_periods=11).max()
    signal = buy.astype(int) - sell.astype(int)
    use = (signal != 0) | close_long | close_short

    changes = {}
    lag = pd.Timedelta(minutes=2)
    year = None
    pending = None
    for t, side, exit_l, exit_s, weight in zip(
        f.index[use], signal[use], close_long[use], close_short[use], size[use]
    ):
        if year != t.year:
            year = t.year
            position = 0
            pending = None
        if pending is not None:
            # At the next decision the previous fill minute is in the past.
            fill, direction = pending
            if fill in bars.index:
                position = direction
            pending = None
        if (t + lag).year != year:
            continue
        if side and side != position and np.isfinite(weight):
            changes[t] = side * weight * (0.5 if side < 0 else 1.0)
            pending = (t + lag, side)
        elif (position > 0 and exit_l) or (position < 0 and exit_s):
            changes[t] = 0.0
            pending = (t + lag, 0)
    return pd.Series(changes, dtype=float, index=pd.DatetimeIndex(list(changes)))
