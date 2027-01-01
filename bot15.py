"""BTC breakout on observed four-hour endpoints, reset to flat each January."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit sparse changes in target fraction for all supplied years.

    An endpoint is present only if the xx:59 candle immediately before a
    UTC four-hour boundary was observed. Missing candles are never imputed.
    The price channel and volatility window persist through year changes.
    """
    idx = bars.index
    endpoints = (idx.minute == 59) & (idx.hour % 4 == 3)
    close = bars.loc[endpoints, "close"]
    previous = close.shift()
    entry = previous.rolling(42)
    exit_ = previous.rolling(21)
    vol = np.log(close).diff().rolling(120).std(ddof=1) * np.sqrt(6)
    signals = pd.DataFrame({
        "buy": close > entry.max(),
        "sell": close < entry.min(),
        "exit_long": close < exit_.min(),
        "exit_short": close > exit_.max(),
        "size": (.025 / vol).clip(upper=1.) ** 2,
    })

    changes = {}
    year = pending = None
    side = 0
    lag = pd.Timedelta(minutes=2)
    for t, buy, sell, exit_long, exit_short, size in signals.itertuples():
        if t.year != year:
            side, pending, year = 0, None, t.year
        if pending is not None:
            # At this decision the earlier execution minute has passed.
            when, requested_side = pending
            if when in idx:
                side = requested_side
            pending = None
        if (t + lag).year != year or not np.isfinite(size):
            continue
        if (side == 1 and exit_long) or (side == -1 and exit_short):
            requested = 0
        elif side == 0 and (buy or sell):
            requested = 1 if buy else -1
        else:
            continue
        changes[t] = size * (1. if requested == 1 else .5) * requested
        pending = (t + lag, requested)
    return pd.Series(changes, index=pd.DatetimeIndex(list(changes)), dtype=float)
