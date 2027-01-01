"""BTC-only six-hour channel and pullback signals. No fitted state."""

import pandas as pd


def orders(bars, macro):
    """Emit explicit net targets on observed candle open times, for all input years."""
    # Six-hour closes are sampled from actual minutes only. Gaps extend lookbacks.
    idx = bars.index
    sampled = (idx.hour % 6 == 5) & (idx.minute == 59)
    close = bars.close.loc[sampled]
    past = close.shift(1)
    ema = close.ewm(span=56, adjust=False, min_periods=56).mean()

    # Each breakout stays active until an opposite breakout or a faster exit.
    break_up = close > past.rolling(40).max()
    break_down = close < past.rolling(40).min()
    exit_long = close < past.rolling(12).min()
    exit_short = close > past.rolling(12).max()

    # The second signal buys a local low above a rising moving average.
    dip = (close < past.rolling(4).min()) & (close > ema) & (ema > ema.shift(4))
    exit_dip = (close > past.rolling(4).max()) | (close < ema)

    signals = zip(close.index, break_up, break_down, exit_long, exit_short, dip, exit_dip)
    events = {}
    year = None
    channel = pullback = held = 0.0
    pending = None
    for t, up, down, low, high, enter, leave in signals:
        if t.year != year:
            year = t.year
            channel = pullback = held = 0.0
            pending = None

        # The previous order is at least six hours old. Its expiry is known now.
        if pending is not None:
            fill_time, target = pending
            if fill_time in idx:
                held = target
            pending = None

        if up:
            channel = 0.5
        elif down:
            channel = -0.25
        elif (channel > 0 and low) or (channel < 0 and high):
            channel = 0.0

        if enter:
            pullback = 0.5
        elif leave:
            pullback = 0.0

        weight = channel + pullback
        # The simulator liquidates at year-end. Do not send an order into January.
        if t.month == 12 and t.day == 31 and t.hour == 23:
            continue
        if weight != held:
            events[t] = weight
            pending = (t + pd.Timedelta(minutes=2), weight)

    return pd.Series(list(events.values()), index=pd.DatetimeIndex(events), dtype=float)
