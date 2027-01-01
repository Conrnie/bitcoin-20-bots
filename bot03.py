"""BTC long/flat. Four-hour data, eight-hour decisions, trailing windows only."""
import numpy as np
import pandas as pd


def _signals(bars):
    # Use the actual final observed minute as the stamp of every nonempty bucket.
    # An incomplete bucket cannot trigger an order until its boundary is observed.
    bucket = bars.index.floor("4h")
    b = bars.groupby(bucket).agg(
        price=("close", "last"), volume=("volume", "sum"),
        buy=("taker_buy_volume", "sum")
    )
    b.index = bars.index.to_series().groupby(bucket).last().to_numpy()
    day, month, base = 6, 168, 540
    logp = np.log(b.price)
    change = logp.diff(day)
    share = b.buy.rolling(day).sum() / b.volume.rolling(day).sum()
    slope = share.rolling(base).cov(change) / change.rolling(base).var()
    residual = share - slope * change
    pressure = ((residual.rolling(month).mean() - residual.rolling(base).mean())
                * np.sqrt(28) / residual.rolling(base).std())

    squares = logp.diff().pow(2)
    trend = logp.diff(month) / squares.rolling(month).sum().pow(0.5)
    pullback = -change / squares.rolling(day).sum().pow(0.5)
    daily_risk = (day * squares.rolling(84).mean()).pow(0.5)
    signals = pd.DataFrame(dict(pressure=pressure, trend=trend,
                                pullback=pullback, risk=daily_risk)).round(8)
    t = signals.index
    return signals[(t.minute == 59) & ((t.hour + 1) % 8 == 0)]


def orders(bars, macro):
    """Emit target weights on observed signal minutes. Macro is intentionally unused."""
    if bars.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    indicators = _signals(bars)
    z = indicators[["trend", "pressure", "pullback"]].clip(-2, 2)
    score = 0.5 * (z.trend + z.pressure) + 0.5 * z.pullback
    size = (0.025 / indicators.risk).clip(upper=1.0)
    decisions = pd.DataFrame(dict(score=score, size=size)).dropna()
    stamps, targets = [], []
    year = None
    delay = pd.Timedelta(minutes=2)
    for now, value, weight in decisions.itertuples():
        if now.year != year:
            year = now.year
            last = 0.0
            pending = None
        # The previous order is at least eight hours old. Only prior fills matter.
        if pending is not None:
            due, target = pending
            i = bars.index.searchsorted(due)
            if i < len(bars) and bars.index[i] == due:
                last = target
            pending = None

        if value > 0.3:
            desired = weight
        elif value < -0.3:
            desired = 0.0
        else:
            desired = weight if last > 0 else 0.0

        crossing = (last == 0.0) != (desired == 0.0)
        if (crossing or abs(desired - last) >= 0.15) and (now + delay).year == year:
            stamps.append(now)
            targets.append(desired)
            pending = (now + delay, desired)
    return pd.Series(targets, index=pd.DatetimeIndex(stamps), dtype=float)
