"""BTC long/flat channel strategy, variant 11. All times are UTC."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit target changes for every supplied year, independently starting flat."""
    index = bars.index
    hourly = bars.close[index.minute == 30]
    x = hourly[hourly.index.hour % 4 == 0].astype(float)

    # Count observed samples only. No replacement quotes during outages.
    prior = x.shift(1)
    enter = x > prior.rolling(12 * 6).max()
    leave = x < prior.rolling(4 * 6).min()
    returns = np.log(x).diff()
    volatility = returns.rolling(28 * 6).std(ddof=1) * np.sqrt(365 * 6)
    weight = (0.35 / volatility).clip(upper=1.0).fillna(0.0)

    year = None
    long = False
    pending = None
    signals = []
    targets = []
    delay = pd.Timedelta(minutes=2)
    for t, buy, sell, size in zip(x.index, enter, leave, weight):
        if year != t.year:
            year = t.year
            long = False
            pending = None
        # A previous signal was sent at least four hours ago. Only that
        # earlier execution minute matters for inferring the current position.
        if pending is not None:
            fill, target = pending
            if fill in index:
                long = target > 0
            pending = None
        if long and sell:
            target = 0.0
        elif not long and buy and size > 0:
            target = float(size)
        else:
            continue
        signals.append(t)
        targets.append(target)
        pending = t + delay, target
    return pd.Series(targets, index=pd.DatetimeIndex(signals), dtype=float)
