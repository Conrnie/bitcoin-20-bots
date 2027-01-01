"""BTC long breakouts. V1, fixed using 2018–21 only."""
import pandas as pd
import numpy as np

def orders(bars, macro):
    if bars.empty:
        return pd.Series(index=pd.DatetimeIndex([]), dtype=float)
    times = bars.index
    grid = pd.date_range(times[0].normalize() + pd.Timedelta(minutes=239),
                         times[-1], freq='4h')
    prices = bars.close.reindex(grid)
    prior = prices.shift()
    high = prior.rolling(60, min_periods=50).max()
    low = prior.rolling(60, min_periods=50).min()
    exit_low = prior.rolling(24, min_periods=20).min()
    exit_high = prior.rolling(24, min_periods=20).max()
    vol = np.log(prices).diff().rolling(120, min_periods=100).std(ddof=1)*np.sqrt(2190)
    frame = pd.concat([prices, high, low, exit_low, exit_high, vol], axis=1, ignore_index=True)
    frame = frame.iloc[60:].dropna(subset=list(frame.columns[:5]))
    year = pending = None
    invested = False
    signals = {}
    for t, price, top, bottom, stop, ceiling, sigma in frame.itertuples(name=None):
        if year != t.year:
            year, invested, pending = t.year, False, None
        if pending is not None:
            fill, new_state = pending
            if fill < t and fill in times:
                invested = new_state
            pending = None
        fill = t + pd.Timedelta(minutes=2)
        if fill.year != year:
            continue
        if not invested and price > top and np.isfinite(sigma):
            signals[t] = min(1.0, 0.40 / max(0.01, sigma))
            pending = (fill, True)
        elif invested and price < stop:
            signals[t] = 0.0
            pending = (fill, False)
    return pd.Series(list(signals.values()), index=pd.DatetimeIndex(list(signals)), dtype=float)
