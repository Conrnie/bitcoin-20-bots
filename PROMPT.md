Build a Bitcoin trading strategy that you expect to be profitable after costs on data you have never seen.

Use only the supplied 2018–2024 data. Trade Bitcoin only. Available inputs:

- BTCUSDT spot, one-minute bars: open, high, low, close, BTC volume, USDT volume, trade count and taker buy BTC volume.
- Daily observations: S&P 500 (SP500 and ^GSPC), Nasdaq 100, Dow Jones, Russell 2000, Philadelphia Semiconductor Index, VIX, US 10-year Treasury yield, DXY (from 2020), and ETFs SPY, QQQ, TLT, GLD, SLV and USO. Use available_utc. Coverage varies and some observations are missing.
- Historical BTC funding from September 10, 2019 is used for accounting only.

Choose your own chronological splits and approach. You may invent indicators, use machine learning, or try something else entirely.

Follow RULES.md. Spend at least 10 and at most 30 minutes actively researching, including computation. No waiting to meet the minimum. Challenge early findings with robustness checks. Aim for at least 12 completed trades per year on average (84 over seven years). Fewer are acceptable if justified with explicit uncertainty. Do not trade to meet a quota. You have up to 30 variants, then 10 minutes for one optional revision after feedback. Use only information available at decision time. Record every variant you test. Explain how you checked for overfitting, how much uncertainty remains, and how trying multiple ideas affects your conclusions.

Submit one reproducible Python strategy and a short research log. If you find no convincing edge, say so and submit your best candidate anyway.

## Research budget

- V1: 10–30 minutes of active research, including computation. One CPU thread, no GPU, at most 30 distinct configurations. A configuration is a unique combination of trading rules, model, parameters and features. Count every evaluated configuration in a grid separately. Repeating the same configuration on chronological folds does not count again. Log all folds, seeds and changes.
- V2: 10 additional minutes on the original development data, after one aggregate report. Keep V1 or submit a single documented change within the same strategy. Test at most one revised configuration. No additional evaluation feedback.
- Deliver a self-contained strategy.py implementing orders(bars, macro), with fixed parameters and fitted state embedded if required. Keep research files separate. Log any statistical test, null hypothesis and adjustment for dependence and multiple testing. No required p-value or minimum return.
