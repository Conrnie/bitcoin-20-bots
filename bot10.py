"""BTC six-hour trend with a volatility-scaled entry band. All times UTC."""
import numpy as np
import pandas as pd


def orders(bars, macro):
    """Emit explicit order changes; the execution engine owns all accounting."""
    # Require the actual closing minute. A missing endpoint is skipped.
    hourly = bars.close.loc[bars.index.minute == 59]
    price = np.log(hourly.loc[hourly.index.hour % 6 == 5])
    n = 100
    rms = price.diff().pow(2).rolling(n).mean().pow(0.5)
    score = (price - price.rolling(n).mean()) / (rms * np.sqrt(n / 3))
    risk_weight = (0.45 / (np.sqrt(365 * 4) * rms)).clip(upper=1.)
    changes = {}
    year = None
    pending = None
    position = 0

    for time, z, weight in zip(price.index, score.to_numpy(), risk_weight.to_numpy()):
        if time.year != year:
            # Annual tests always start flat, even when indicators have history.
            year, position, pending = time.year, 0, None
        if pending is not None:
            # Last decision is >=6 hours old. Its fill time is already past.
            fill, target = pending
            if fill in bars.index:
                position = target
            pending = None
        if not np.isfinite(z) or not np.isfinite(weight) or weight <= 0:
            continue
        if time.month == 12 and time.day == 31 and time.hour == 23:
            continue  # Would fill after the annual reset.

        if z >= 0.7:
            desired = 1
        elif z <= -0.7:
            desired = -1
        elif position * z <= 0:
            desired = 0
        else:
            desired = position

        if desired != position:
            changes[time] = {1: weight, -1: -0.5*weight, 0: 0.}[desired]
            pending = (time + pd.Timedelta(minutes=2), desired)

    return pd.Series(changes, dtype=float, index=pd.DatetimeIndex(list(changes)))
