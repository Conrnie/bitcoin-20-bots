"""BTC channel strategy. Closed observations only, no fitted state."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit target changes indexed by the minute whose close made the decision.

    Sample observed UTC 03:59, 07:59, ..., 23:59 closes. A gap is skipped,
    so 84 and 42 observations need not be exactly 14 and 7 days.
    """
    idx = bars.index
    if not len(idx):
        return pd.Series(index=pd.DatetimeIndex([]), dtype=float)

    start = idx[0].normalize() + pd.Timedelta(hours=3, minutes=59)
    grid = pd.date_range(start, idx[-1], freq="4h")
    close = bars.close.loc[grid[grid.isin(idx)]]
    history = close.shift(1)
    signals = pd.DataFrame({
        "buy": close > history.rolling(84).max(),
        "sell": close < history.rolling(84).min(),
        "exit_long": close < history.rolling(42).min(),
        "exit_short": close > history.rolling(42).max(),
        "sigma": np.log(close).diff().ewm(
            span=120, min_periods=42, adjust=False
        ).std() * np.sqrt(6),
    })

    changes = {}
    lag = pd.Timedelta(minutes=2)
    year, side, pending = None, 0, None
    for t, buy, sell, exit_long, exit_short, sigma in signals.itertuples(name=None):
        if t.year != year:
            year, side, pending = t.year, 0, None
        if pending is not None:
            # At the next decision the requested fill is already in the past.
            fill, desired = pending
            if fill in idx:
                side = desired
            pending = None

        if (t + lag).year != year or not np.isfinite(sigma):
            continue
        if buy:
            target = 1
        elif sell:
            target = -1
        elif (side > 0 and exit_long) or (side < 0 and exit_short):
            target = 0
        else:
            target = side

        if target != side:
            limit = .95 if target > 0 else .70
            changes[t] = target * min(limit, .025 / max(sigma, 1e-8))
            pending = (t + lag, target)

    return pd.Series(list(changes.values()), index=pd.DatetimeIndex(list(changes)), dtype=float)
