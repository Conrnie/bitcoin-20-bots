"""Signal replay with your own UTC minute data. Supply history from 2018 for the original test."""
import argparse, importlib
from pathlib import Path
import pandas as pd
from engine import simulate
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--year',type=int,required=True)
    p.add_argument('--bot',type=int,choices=range(1,21))
    args=p.parse_args()
    years = sorted(d for d in args.folder.iterdir() if d.is_dir() and d.name.isdigit() and int(d.name)<=args.year)
    bars = pd.concat(pd.read_parquet(d/'btc.parquet') for d in years)
    if bars.index.tz or not bars.index.is_monotonic_increasing or not bars.index.is_unique or bars.index.max().year!=args.year:
        raise ValueError('Use unique sorted UTC-naive bars ending in the requested year')
    rates = pd.read_csv(args.folder/str(args.year)/'funding.csv', index_col=0,parse_dates=True).rate
    rates=rates.astype(float); rates.index=pd.to_datetime(rates.index)
    current=bars[bars.index.year==args.year]
    for i in ([args.bot] if args.bot else range(1,21)):
        signals = importlib.import_module(f'bot{i:02}').orders(bars,pd.DataFrame())
        stats,_,_=simulate(current,signals[signals.index.year==args.year],rates)
        print(f'{i:02}',stats)
if __name__=='__main__':
    main()
