# One prompt, twenty Bitcoin bots

A Just Vex experiment. What changes if you ask the same AI to design a profitable Bitcoin strategy twenty times?

## Check the episode in under a minute

Use Python 3.12. Download this repository as a ZIP and open a terminal in the extracted folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

On Windows use `.venv\Scripts\activate`. The replay checks 5,106 trade returns against the annual results, then ranks all twenty strategies. It requires no API keys or market downloads. See bot08.py for the two-year winner, bot10.py for the development winner and bot01.py alongside bot18.py for the twin breakout rules.

| Test | Result |
|---|---|
| 2025 validation | 3 profitable |
| 2026 final test | 14 profitable, all 20 ahead of BTC spot |
| 2025–26 linked | 12 profitable |
| Set each best trade to zero | 5 profitable |
| Set each best three to zero | 0 profitable |

The last two rows are hindsight sensitivity checks. They hold all other percentage returns fixed. They do not model an executable exit rule.

## Run the signals on your own bars

```sh
python run.py data --year 2026 --bot 8
python run.py data --year 2026
```

Supply one subfolder per year, e.g. data/2018 through data/2026. Each contains btc.parquet with a sorted unique timezone-naive UTC DatetimeIndex of BTCUSDT spot minute opens and numeric columns open, high, low, close, volume, quote_volume, trades, taker_buy_volume. Keep missing bars missing. Include funding.csv with header utc,rate and UTC timestamps and decimal rates (positive means longs pay). A header alone disables funding and changes results. The original funding series starts September 10, 2019. Raw exchange feeds are excluded. Starting later changes indicator history. No final bot used the extra macro data.

The runner sends historical context through the chosen year to orders(), then simulates only that year's signals. Each year starts flat at 10,000 USDT. A signal based on the 12:00 candle fills at 12:02 open or expires. Each side pays 5 basis points commission and 2 slippage. Target exposure is capped at 1× at rebalance. BTC units stay fixed between fills. Funding applies before fills. The engine closes positions at year-end. Spot prices plus synthetic shorts and funding approximate execution, with no order book or liquidation model.

## How to read the files

- PROMPT.md and RULES.md preserve the initial research brief. We used 2018–24 for development. After 2025 each bot received its own summary, then its trades for an additional 5–20 minute review. All kept their frozen rules. Only 2026 was reserved for the final test.
- annual.csv gives net percentage returns. BTC is spot, LONG includes modeled trading frictions and funding. Compound the annual factors to link years. Development results include selection bias.
- trades.csv records individual trades, with ret in percent and net in simulated USDT. metrics.csv includes period totals, drawdowns and sensitivity tests. exposure.csv uses gross absolute exposure, including shorts. daily_return is the daily rebalanced BTC/cash comparison based on realized exposure, known only in hindsight.
- The bots share a market and frequently share entries. Twenty answers do not constitute twenty independent trials. These are historical simulations. No exchange orders are submitted.
