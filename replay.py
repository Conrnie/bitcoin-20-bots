"""Recompute the linked results from the included trade ledger, offline."""
import pandas as pd
from pathlib import Path
root = Path(__file__).parent
trades = pd.read_csv(root/'trades.csv')
annual = pd.read_csv(root/'annual.csv').pivot(index='bot',columns='year',values='ret')
bots = [f'{i:02}' for i in range(1,21)]
def link(r):
    return ((1+r/100).prod()-1)*100
if __name__ == '__main__':
    assert len(trades)==5106
    rows = []
    for i,bot in enumerate(bots,1):
        a = annual.loc[bot]
        subset = trades[trades.bot==i]
        for year,g in subset.groupby('year'):
            assert abs(link(g.ret)-a[year])<0.01,(bot,year)
        r = subset[subset.year>=2025].ret.sort_values(ascending=False)
        rows.append([bot,link(a.loc[:2024]),a[2025],a[2026],link(r),link(r.iloc[1:]),link(r.iloc[3:])])
    table=pd.DataFrame(rows,columns=['Bot','Dev %','2025','2026','Both','No best','No top 3'])
    print(table.sort_values('Both',ascending=False).round(2).to_string(index=False))
    print('Profitable bots:',(table[['Both','No best','No top 3']]>0).sum().to_dict())
    for start in [2018,2019]:
        totals=annual.loc[:,start:].apply(link,axis=1)
        print(start,'to 2026:',sum(totals[bots]>totals.BTC),'beat spot')
