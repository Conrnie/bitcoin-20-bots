"""BTC long breakouts. Frozen V1, #11. No training or external data."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit explicit changes at observed minute-59 opens. Start flat each year.

    Enter after an hourly close above all observed hourly closes in the preceding
    10 days. Exit on a 4-day low. Size once, from 14 days of hourly volatility.
    """
    s = bars.close[bars.index.minute == 59].astype(float)
    ceiling = s.rolling("10D", closed="left", min_periods=216).max()
    floor = s.rolling("4D", closed="left", min_periods=87).min()
    contiguous = s.index.to_series().diff().eq(pd.Timedelta(hours=1))
    r = np.log(s).diff().where(contiguous)
    daily_vol = np.sqrt(24 * r.pow(2).rolling("14D", min_periods=303).mean())
    size = (0.014 / daily_vol.clip(lower=0.0001)).clip(upper=1).round(3)
    enter = (s > ceiling) & size.notna()
    leave = s < floor

    times, targets = [], []
    year, pending = None, None
    held = False
    delay = pd.Timedelta(minutes=2)
    for t, buy, sell, weight in zip(s.index, enter.to_numpy(), leave.to_numpy(), size.to_numpy()):
        if year != t.year:
            year, held, pending = t.year, False, None
        retry = False
        if pending is not None:
            # Previous signal was at least an hour ago. Its fill is observable.
            if pending in bars.index:
                held = not held
            else:
                retry = held  # Retry failed close. A failed buy needs a new breakout.
            pending = None
        if (held and (sell or retry)) or (not held and buy):
            times.append(t)
            targets.append(0.0 if held else float(weight))
            pending = t + delay
    return pd.Series(targets, index=pd.DatetimeIndex(times), dtype=float)
