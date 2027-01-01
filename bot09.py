"""BTCUSDT close-channel breakout in the direction of a 60-day price regime.

Input timestamps are the OPEN of observed one-minute candles (naive UTC).
No macro, model fit or funding inputs. Annual portfolios start and finish flat.
"""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit new targets only, stamped on the observed decision candle."""
    idx = bars.index
    sample = (idx.hour % 4 == 3) & (idx.minute == 59)
    price = bars.close.loc[sample]

    def prior(series, hours):
        # Exclude the decision price and require about 90% coverage.
        return series.rolling(pd.Timedelta(hours=hours), closed="left",
                              min_periods=int(0.9 * hours / 4))

    delta = price.index.to_series().diff()
    returns = np.log(price).diff().where(delta == pd.Timedelta(hours=4))
    vol = prior(returns, 240).std() * np.sqrt(365 * 6)
    mean = prior(price, 1440).mean()
    entry = prior(price, 120)
    exit_ = prior(price, 60)
    data = zip(price.index, price, entry.max(), entry.min(),
               exit_.max(), exit_.min(), mean, vol)
    times, targets = [], []
    year = None
    delay = pd.Timedelta(minutes=2)
    for t, px, hi, lo, exit_hi, exit_lo, avg, sigma in data:
        if year != t.year:
            year = t.year
            side = 0
            awaiting = None
        if awaiting is not None:
            # At the next sampled close the scheduled fill is already past.
            # An absent fill candle cancels the last intended state change.
            if awaiting not in idx:
                side = old_side
            awaiting = None

        old_side = side
        if (side > 0 and px < exit_lo) or (side < 0 and px > exit_hi):
            side = 0
        if side == 0 and sigma > 0:
            if px > hi and px > avg:
                side = 1
            elif px < lo and px < avg:
                side = -1
        if side != old_side:
            size = min(1.0, 0.35 / sigma) if side else 0.0
            times.append(t)
            targets.append(size if side > 0 else -0.5 * size)
            awaiting = t + delay
    return pd.Series(targets, index=pd.DatetimeIndex(times), dtype=float)
