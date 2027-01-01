"""C21. BTC-only long/flat 4h channel majority. UTC, no fitted state."""
import numpy as np
import pandas as pd

GRID = [(n,k,quantile) for quantile in (False,True)
        for n in (7,14,28) for k in (2,4,8)]

def snapshots(bars):
    idx = bars.index
    select = (idx.minute == 59) & ((idx.hour+1)%4 == 0)
    return bars.close.loc[select].astype(float)

def volatility(c):
    adjacent = c.index.to_series().diff().eq(pd.Timedelta(hours=4))
    r = np.log(c).diff().where(adjacent)
    rms = np.sqrt(6*r.pow(2).rolling('14D', min_periods=68).mean())
    return rms

def signals(c, grid):
    cache = {}
    for n,k,quantile in grid:
        for period, q in ((n, .90 if quantile else 1.),(k, .25 if quantile else 0.)):
            if (period,q) not in cache:
                past = c.rolling(f'{period}D', closed='left',
                                 min_periods=int(np.ceil(period*6*.8)))
                cache[period,q] = past.quantile(q)
    enter = np.column_stack([(c > cache[n,.90 if quantile else 1.]).to_numpy()
                             for n,k,quantile in grid])
    exit_ = np.column_stack([(c < cache[k,.25 if quantile else 0.]).to_numpy()
                             for n,k,quantile in grid])
    # Longer entry windows can coexist with higher short-window exit levels.
    # An exit always has priority over entry.
    return enter & ~exit_, exit_

def run(index, c, vol, enters, exits):
    valid = np.isfinite(vol)
    w = np.minimum(1., .02 / vol.clip(lower=1e-8).to_numpy())
    target = {}
    known_year = None
    votes = np.zeros(enters.shape[1],dtype=bool)
    threshold = len(votes)/2
    for i,t in enumerate(c.index):
        if t.year != known_year:
            known_year = t.year
            votes[:] = False
            filled = intended = False
            pending = None
        if pending is not None:
            # At the next sampled close the prior fill minute is in the past.
            if pending in index:
                filled = intended
            pending = None
        if valid.iloc[i]:
            votes |= enters[i]
        votes &= ~exits[i]
        count = votes.sum()
        if count != threshold:
            intended = bool(count > threshold)
        if filled != intended and (valid.iloc[i] or not intended):
            target[t] = float(w[i]) if intended else 0.
            pending = t + pd.Timedelta(minutes=2)
    return pd.Series(list(target.values()), dtype=float, index=pd.DatetimeIndex(target.keys()))

def orders(bars, macro):
    """Return sparse target changes stamped with observed minute open.

    Uses each observed 03:59, 07:59, ..., 23:59 UTC minute close. A Jan 1
    state reset matches separate annual liquidations. Window statistics still
    include available history. Missing endpoints are never imputed.
    """
    sampled = snapshots(bars)
    if sampled.empty:
        return pd.Series(index=pd.DatetimeIndex([]),dtype=float)
    enter, exit_ = signals(sampled, GRID)
    return run(bars.index, sampled, volatility(sampled), enter, exit_)
