"""Five-day BTC momentum confirmed by relative taker buying (V1, #12)."""
import numpy as np
import pandas as pd


def _scores(bars):
    """Emit scores only at the final observed minute of complete clock bins."""
    h = bars.resample("6h").agg({
        "close": "last", "high": "max", "low": "min",
        "volume": "sum", "taker_buy_volume": "sum",
    })
    h.index += pd.Timedelta(minutes=359)
    h = h[h.index <= bars.index[-1]].copy()
    # Leave bins without the decision minute missing. Never infer a candle.
    h.loc[~h.index.isin(bars.index), :] = np.nan

    r = np.log(h.close).diff()
    scale = np.log(h.high / h.low).ewm(span=80, min_periods=40).mean()
    momentum = 1.5 * (r / scale).clip(-3, 3)
    flow = 2 * h.taker_buy_volume / h.volume - 1
    history = flow.ewm(span=240, min_periods=60)
    taker = ((flow - history.mean()) / history.std()).clip(-3, 3)

    score = (0.75 * momentum + 0.25 * taker).rolling(20).sum() / np.sqrt(20)
    risk = r.ewm(span=80, min_periods=40).std() * np.sqrt(1460)
    size = (0.45 / risk).clip(upper=0.90)
    return score, size


def orders(bars, macro):
    """Consume sorted observed minute bars. Return changes for all input years."""
    if bars.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    score, size = _scores(bars)
    lag = pd.Timedelta(minutes=2)
    changes = {}
    year = None
    for t, z, w in zip(score.index, score.to_numpy(), size.to_numpy()):
        if t.year != year:
            year = t.year
            side = 0
            pending = None
        if pending is not None:
            # At the next six-hour decision this fill is already in the past.
            fill, old_side = pending
            if fill not in bars.index:
                side = old_side
            pending = None
        if not (np.isfinite(z) and np.isfinite(w)):
            continue
        if z >= 1:
            target = 1
        elif z <= -1:
            target = -1
        elif z * side <= 0:
            target = 0
        else:
            continue
        if target != side:
            changes[t] = float(w * target * (0.5 if target < 0 else 1))
            pending = (t + lag, side)
            side = target
    return pd.Series(changes, dtype=float, index=pd.DatetimeIndex(list(changes)))
