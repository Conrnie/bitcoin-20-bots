"""BTC continuation after a counter-move. All parameters fixed before confirmation."""
import numpy as np
import pandas as pd


def _signals(bars):
    # All lags count observed UTC 4-hour endpoints. No imputed prices.
    minute59 = bars.index[bars.index.minute == 59]
    endpoints = minute59[minute59.hour % 4 == 3]
    price = bars.loc[endpoints, "close"]
    log_price = np.log(price)
    sigma = log_price.diff().ewm(halflife=60, min_periods=42).std().shift(1)
    weekly_z = log_price.diff(42) / (np.sqrt(42) * sigma)
    medium = log_price.diff(120)
    daily = log_price.diff(6)
    go_long = (weekly_z > 1) & (medium > 0) & (daily < 0)
    go_short = (weekly_z < -1) & (medium < 0) & (daily > 0)
    return pd.DataFrame({
        "direction": np.select([go_long, go_short], [1, -1], default=0),
        "vol": sigma * np.sqrt(6),
        "price": price,
    }, index=endpoints)


def _decisions(bars, schedule):
    year = None
    pending = None
    side = 0
    events = {}
    lag = pd.Timedelta(minutes=2)
    lifetime = pd.Timedelta(days=5)
    for t, signal, vol, price in schedule.itertuples(name=None):
        if year != t.year:
            year = t.year
            side = 0
            pending = None
        # A previous decision is at least four hours old at this point.
        # Check only its already-observable execution minute.
        if pending is not None:
            fill, target_side, expiry = pending
            if fill <= t and fill in bars.index:
                side = target_side
                basis = float(bars.at[fill, "open"])
                expires = expiry
            pending = None
        if (t + lag).year != year:
            continue  # Execution would fall outside this annual simulation.
        if side and signal == side:
            expires = t + lifetime
        if side and side * (price / basis - 1) <= -0.12:
            wanted = 0
        elif signal:
            wanted = signal
        elif side and t >= expires:
            wanted = 0
        else:
            continue
        if wanted == side:
            continue  # Extend without rebalancing.
        weight = 0.0
        if wanted:
            if not np.isfinite(vol) or vol <= 0:
                continue
            weight = min(0.90, 0.025 / vol) * (1.0 if wanted > 0 else -0.5)
        events[t] = weight
        pending = t + lag, wanted, t + lifetime
    return pd.Series(list(events.values()), index=pd.DatetimeIndex(list(events)), dtype=float)


def orders(bars, macro):
    """Emit sparse changes in target fraction indexed by observed candle open."""
    return _decisions(bars, _signals(bars))
