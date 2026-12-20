# Second test

Written and pushed on 2026-12-20, before either new file was unpacked. It repeats
what the first test got wrong, and asks how long a model lasts.

## Days

| day | why |
|---|---|
| Monday, December 30, 2019 | two months after the last day used; between the holidays |
| Friday, August 13, 2021 | 22 months after the last day used |

Each is scored once, with the files committed here. Nothing is fitted on them, and
January 30, 2020 was not used to fit or choose anything below.

## What is frozen

All models were fitted on July 30, August 30 and October 18, 2019. October 30, 2019
decided when networks stop, which seed is kept, and the trading cut-offs.

| name | what | file |
|---|---|---|
| imbalance, linear, network | the published models, unchanged | `models/` as before |
| richer_linear | logistic regression that can saturate and react to spread, depth and pace | `linear_richer.txt` |
| network_fast | the same network with order flow, trades and momentum over 1 and 10 ms added | `network_fast.txt` |

Trading cut-offs are in `models/cutoffs.txt`: for each signal, the one that trades
the same volume as queue imbalance did on October 30, within 2%. The maker goes
through the order manager, so its 300-share limit holds.

Symbols that changed name or disappeared are left out, not replaced.

## Questions

"Each move once" weights every price move equally, however many samples it has.
Intervals are 95%.

1. **Does the network beat a fair linear model?** network over richer_linear, each
   move once.
2. **Do the 1 and 10 ms flows help?** network_fast over network, each move once.
3. **Does the market maker lose less after a fill?** Price move one second after a
   fill: network minus imbalance, and network minus richer_linear.

**Yes** means the interval is above zero on both days. Above zero on one day only is
reported as mixed. Anything else is a no.

Also reported, without a verdict: the same comparisons with every sample weighted
equally, log loss, accuracy and AUC for every model, P&L per share with and without
the assumed rebate, and network_fast in the trading test. On October 30 the P&L
intervals were about 0.2 cents wide on each side, larger than any difference seen,
so one or two days can't settle P&L.

Intervals for predictions resample half hours across all symbols at once. Intervals
for trading resample symbols and half hours together, because symbols share shocks.

## What October 30 showed, for comparison

It was used for choices, so these are hopes, not results. Network over richer_linear
+0.0065. network_fast over network +0.0111. Price move after a fill: network minus
imbalance +0.118 cents (0.033 to 0.208), network minus richer_linear +0.034 cents
(-0.043 to 0.127). network_fast predicts best but was worse than network on that last
measure, by 0.075 cents.

## Commands

```
build/extract <day> build/<date>.bin
uv run python train/second_test.py predict build/20191230.bin build/20210813.bin
build/trade score <day> build/<date>.tsv
uv run python train/second_test.py trade build/20191230.tsv build/20210813.tsv
```

## What happened

Run on 2026-12-20, each day once, with the files as committed above.

1. **Yes.** +0.0063 (0.0056 to 0.0073) and +0.0068 (0.0055 to 0.0076).
2. **Yes.** +0.0117 (0.0105 to 0.0127) and +0.0138 (0.0129 to 0.0146).
3. **Mixed** against queue imbalance: +0.080 cents (-0.0004 to +0.147) and +0.074
   (+0.035 to +0.122). **No** against richer_linear: -0.054 (-0.118 to +0.008) and
   +0.016 (-0.032 to +0.055).

Left out because they changed name: BBT on both days, MYL in 2021. Full output is in
`models/second_test.txt`.
