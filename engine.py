"""BTC arena. Naive timestamps always UTC. Signals indexed by observed candle OPEN."""
from pathlib import Path
import numpy as np
import pandas as pd
import json, hashlib

def simulate(bars,orders,rates):
    """Sparse series, values specify new signed target at each explicit rebalance."""
    idx=bars.index
    if not len(idx) or not idx.is_unique or not idx.is_monotonic_increasing: raise ValueError('bars')
    for s in (orders,rates):
        if not s.index.is_unique or not s.index.is_monotonic_increasing or not np.isfinite(s).all(): raise ValueError('events')
    if not orders.index.isin(idx).all() or (orders.abs()>1).any(): raise ValueError('invalid order')
    px=bars.open.to_numpy(float)
    if not np.isfinite(px).all() or (px<=0).any(): raise ValueError('price')
    # A bar stamped 12:00 closes at 12:01. Wait another full minute.
    at=idx.get_indexer(orders.index+pd.Timedelta(minutes=2)) if len(orders) else []
    fills={i:float(w) for i,w in zip(at,orders) if i>=0}
    fees={}
    for t,r in rates.items():
        i=int(idx.searchsorted(t))
        if i>=len(idx): raise ValueError('funding beyond data')
        fees[i]=fees.get(i,0)+float(r)
    qty=0.; cash=10000.; paid=fund=0.; trades=0
    curve=np.empty(len(px)); start=0; ledger=[]
    for i in sorted(set(fills)|set(fees)|{len(idx)}):
        curve[start:i]=cash+qty*px[start:i]
        if i==len(idx): break
        p=px[i]
        cost=qty*p*fees.get(i,0)
        cash-=cost
        fund+=cost
        if i in fills:
            equity=cash+qty*p
            if equity<=0: raise ValueError('insolvent')
            target=fills[i]*equity/p
            # Cap new notional at target fraction of post-cost equity.
            for _ in range(6):
                target=fills[i]*(equity-abs(target-qty)*p*0.0007)/p
            delta=target-qty
            fee=abs(delta)*p*0.0007
            cash-=delta*p+fee
            paid+=fee
            trades+=int(target!=0 and qty*target<=0)
            if delta: ledger.append((idx[i],p,delta,fee))
            qty=target
        start=i
    last=float(bars.close.iloc[-1])
    exit_fee=abs(qty)*last*0.0007
    if qty: ledger.append((idx[-1]+pd.Timedelta(minutes=1),last,-qty,exit_fee))
    final=cash+qty*last-exit_fee
    if not np.isfinite(final) or min(curve.min(),final)<=0: raise ValueError('insolvent')
    eq=np.r_[10000.,curve,final]
    stats=dict(net_pct=100*(final/10000-1),drawdown_pct=float(100*(eq/np.maximum.accumulate(eq)-1).min()),
               entries=trades,costs=float(paid+exit_fee),funding=float(fund),expired=len(orders)-len(fills),
               funding_events=len(rates))
    return stats,pd.DataFrame(ledger,columns=['utc','price','delta_btc','cost']),pd.Series(eq[1:],index=idx.append(pd.DatetimeIndex([idx[-1]+pd.Timedelta(minutes=1)])))
