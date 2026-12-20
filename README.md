# order-flow-model

Which way will the price move next? This learns the answer from raw Nasdaq order
messages, runs the model inside a C++ trading engine, and asks two questions a
trading desk would: **what does the prediction cost in nanoseconds, and does a
market maker do any better with it?**

The engine is a separate project, [itch-lob](https://github.com/lozlrc/itch-lob),
pinned here as a submodule: order book, exchange simulator and a plain market
maker. This repository adds the features, the models and the experiments.

```
raw ITCH messages -> order book -> 20 order flow features -> linear model   -> market maker
                     (engine/)     (src/features.hpp)        or small network   in the simulator
                                                             (src/model.hpp)    (src/trade.cpp)
```

## Results

Five full NASDAQ days, 1.6 billion messages, 40 active stocks and ETFs. Fitted on
three days (July 30, August 30 and October 18, 2019), every choice made on a
fourth (October 30), then scored **once** on a fifth, **January 30, 2020**, three
months later. The [test plan](TEST_PLAN.md) was committed before any of the four
new days was opened.

**A review after that run found mistakes**, in the trading test above all. They are
listed under [Corrections](#corrections), and the affected claims below say so. The
network's lead over the linear model held up in every check. A [second
test](TEST_PLAN_2.md) on two new days, with the mistakes fixed, is planned and frozen.

### Does order flow help?

The target is the direction of the next midpoint move, whenever it comes. Scored
on 2,754,676 samples from January 30, 2020:

| model | log loss | accuracy | AUC |
|---|---:|---:|---:|
| always 50/50 | 0.6931 | 50.4% | 0.500 |
| queue imbalance only | 0.6559 | 61.3% | 0.656 |
| linear, book as it looks now | 0.6553 | 60.8% | 0.655 |
| linear, book + order flow | 0.6525 | 61.8% | 0.663 |
| network, book as it looks now | 0.6526 | 61.2% | 0.660 |
| **network, book + order flow** | **0.6433** | **62.7%** | **0.676** |

| question | log loss saved | 95% interval | symbols better |
|---|---:|---:|---:|
| flow, in the linear model | 0.0028 | 0.0018 to 0.0036 | 31 of 39 |
| flow, in the network | 0.0093 | 0.0087 to 0.0099 | 37 of 39 |
| network over linear, both with flow | 0.0092 | 0.0085 to 0.0101 | **39 of 39** |

- **Order flow adds to the book in the network.** In this linear model the gain is
  small and doesn't survive counting each price move once (see Corrections).
- **The linear model here is a weak opponent.** One that can bend and react to the
  spread closes 59% of the gap on October 30. The network still beats it in all 40
  symbols.
- **Three quarters of the edge over a coin flip is still queue imbalance**, so a fair
  baseline has to include it.
- The interval resamples five-minute blocks across all symbols at once, because
  samples seconds apart aren't independent, and neither are SPY and QQQ. It covers
  luck within this day, not differences between days.

**Does it go stale?** Models fitted on July 30, 2019 alone, scored later (log loss):

| | Aug 30 | Oct 18 | Oct 30* | Jan 30 |
|---|---:|---:|---:|---:|
| queue imbalance | 0.6517 | 0.6542 | 0.6548 | 0.6558 |
| linear | 0.6455 | 0.6469 | 0.6480 | 0.6528 |
| network | 0.6401 | 0.6414 | 0.6411 | 0.6463 |

Slowly. After six months the network trained on a single day still beats the linear
model trained on three. (* also used to decide when to stop training, so the two
earlier columns had a little help from a later day. Days also differ in how
predictable they are, so compare down a column, not along a row.)

### What does it cost?

July 30 replayed in full with one thing added at a time: seven rounds, order rotated,
medians. Every book update in the 40 symbols gets a prediction, 29.7M in all.

| | engine speed | total cost per prediction |
|---|---:|---:|
| engine alone | 14.0 M msgs/s | |
| + keep the flows up to date | 12.8 M msgs/s | 67 ns |
| + compute the 20 features | 11.9 M msgs/s | 120 ns |
| + linear model | 11.0 M msgs/s | 187 ns |
| + neural network (instead) | 10.3 M msgs/s | 241 ns |

On their own, with inputs already in cache, the linear model takes 13 ns and the
network 90 ns. **Preparing the inputs costs about as
much as running the network.** The first version took
447 ns: keeping the network's sums in SIMD registers, and replacing a logarithm in
each feature with a square root, removed almost half with no loss on validation.
Runs vary by about 5%, or 30 ns a prediction, so small steps in this table are rough.

### Does a market maker do better?

> **These are the numbers from the planned run, which had a bug**: the market maker
> could go past its 300-share limit (to 395 on October 30) when a fill crossed a
> cancel. It's fixed, with the corrected October 30 numbers below. January 30 was not
> run again, so the corrected version hasn't had a test on an unseen day yet.

The engine's market maker quotes 100 shares a side in every symbol and steps back
from the side the signal is against. Only the signal changes. The simulator
charges for real queue position, $0.0030 a share to take and pays $0.0020 to add
(assumed fees). Orders take 20 µs to arrive and fills 20 µs to be reported back;
market data is assumed to arrive instantly. Cut-offs were picked by P&L on October 30,
then run once on January 30:

| signal | shares | P&L | P&L per share | price move 1 s after a fill |
|---|---:|---:|---:|---:|
| none | 11,154,306 | -$20,598 | -0.185¢ | -0.332¢ |
| queue imbalance | 2,251,228 | -$1,848 | -0.082¢ | -0.197¢ |
| linear model | 2,071,656 | -$1,216 | -0.059¢ | -0.143¢ |
| neural network | 1,237,848 | **+$1,682** | **+0.136¢** | **-0.067¢** |

| against queue imbalance | P&L per share | price move after a fill |
|---|---:|---:|
| linear model | +0.02¢ (-0.09 to +0.13) | **+0.05¢ (+0.03 to +0.08)** |
| neural network | **+0.22¢ (+0.07 to +0.38)** | **+0.13¢ (+0.09 to +0.18)** |
| neural network, at equal volume | +0.04¢ (-0.08 to +0.14) | **+0.07¢ (+0.03 to +0.11)** |

Intervals are 95%, from resampling symbols. Bold means zero is outside. A shock that
hits every symbol at once isn't in them, so they are probably too narrow.

- **With better predictions the price moves less against us after a fill**, on
  average. That holds for both models, and for the network at equal volume too.
- **The profit needs more care.** Part of the network's advantage is that its best
  cut-off trades about half as much. At equal volume its P&L per share is better,
  but not by enough to rule out luck.
- **The profit is thinner than the rebate.** It makes 0.14¢ a share while being
  paid 0.20¢ to add liquidity. Without the rebate it would lose money.
- The winning cut-off, 0.05, is the strictest one tried, so a stricter one might do
  better. Trying it now would need another unseen day.

**Corrected, on October 30** (the day used for choices, so a lead and not a test).
Every order now goes through the engine's order manager, and no trader passes 300
shares. At about the same volume:

| signal | shares | P&L per share | price move 1 s after a fill |
|---|---:|---:|---:|
| queue imbalance, cut-off 0.10 | 1,403,648 | 0.018¢ | -0.094¢ |
| linear model, cut-off 0.15 | 1,447,782 | 0.064¢ | +0.020¢ |
| neural network, cut-off 0.15 | 1,488,608 | 0.135¢ | +0.018¢ |

The models still come out ahead of queue imbalance. The network no longer beats the
linear model on the price move after a fill.

## Corrections

Found in a review on 2026-12-20, after the test had been run and published.

1. **The market maker broke its position limit.** It counted only fills it had heard
   about, and forgot a quote as soon as it asked to cancel it. It now trades through
   the order manager, which counts every order that could still fill.
2. **Samples lean towards slow markets.** One every 250 ms means a price that sits
   still for a minute gives hundreds of samples with one shared answer. Counting each
   of the 647,535 price moves on January 30 once, with the same models
   (`train/recheck.py`, 30-minute blocks):

   | | log loss saved | 95% interval | symbols better |
   |---|---:|---:|---:|
   | flow, in the linear model | 0.0032 | -0.0008 to 0.0070 | 30 of 39 |
   | flow, in the network | 0.0157 | 0.0138 to 0.0179 | 39 of 39 |
   | network over linear | 0.0194 | 0.0172 to 0.0219 | 39 of 39 |

   The network's lead doubles. The linear model's gain from flow can no longer be
   told apart from zero.
3. **The linear baseline was too weak.** Logistic regression whose weights can
   saturate and depend on spread, depth and pace (`train/stronger_baseline.py`) saves
   0.0052 over the plain one on October 30. The network saves another 0.0037 (0.0033
   to 0.0041). The first write-up credited the network with what a better linear model
   could have done.
4. **Wording and small things.** "Features cost more than the model" wasn't supported
   by the timings. "Fewer bad fills" was really a better average. AUC didn't handle
   ties; the published values don't change at three decimals.

## How it works

**Features** ([features.hpp](src/features.hpp)). Twenty numbers per symbol, plus six
faster ones that only the second test's extra network reads, each
updated in constant time from the engine's hooks: queue imbalance at the best
price and over five levels, and four kinds of signed volume (best-level order flow
imbalance as defined by Cont, Kukanov and Stoikov, trades, adds, cancels), each
remembered over 0.1, 1 and 10 seconds. Volumes are measured against the typical
size at the best price, so one model serves every symbol.

**No looking ahead.** Features are frozen when the sample is taken, and the label
is filled in later, when the price actually moves. A training sample whose label
only becomes known after the training period is dropped.

**Symmetry.** Swap bid and ask and the signed features flip, so the prediction
should too. The linear model has no intercept, so it must. The network is shown
every sample both ways round.

**Inference** ([model.hpp](src/model.hpp)). The network is 20-32-16-1 with ReLU,
about 1,200 weights, run by 40 lines of portable SIMD with no libraries.

**Tests** (`make test`, with address and undefined-behaviour checks). Features are
compared with a recomputation from the full event history at 6,536 points, and
with the mirrored book. The C++ models match the Python ones to 6e-7 on real inputs.

## Run it

```
git clone --recurse-submodules https://github.com/lozlrc/order-flow-model
make && make test

# five days: 21 GB compressed, 49 GB unpacked
for f in 07302019.NASDAQ_ITCH50 08302019.NASDAQ_ITCH50 S101819-v50.txt \
         10302019.NASDAQ_ITCH50 01302020.NASDAQ_ITCH50; do scripts/fetch_day.sh $f.gz; done

build/extract data/07302019.NASDAQ_ITCH50 build/20190730.bin
build/extract data/08302019.NASDAQ_ITCH50 build/20190830.bin
build/extract data/S101819-v50.txt        build/20191018.bin
build/extract data/10302019.NASDAQ_ITCH50 build/20191030.bin
build/extract data/01302020.NASDAQ_ITCH50 build/20200130.bin

uv run python train/train.py build/20*.bin       # the last day is the test
uv run python train/recheck.py build/20191030.bin build/20200130.bin
uv run python train/stronger_baseline.py build/201*.bin
build/trade choose data/10302019.NASDAQ_ITCH50   # how models/cutoffs.txt was made
build/bench data/07302019.NASDAQ_ITCH50
```

`train.py` also accepts a single day, split by clock time. The trading code behind
the first test is at commit 763be48. The second test's commands are in its plan.

## What this doesn't show

- **One test day.** January 30, 2020 was busier than the training days (423M
  messages against about 300M). One good day isn't a track record.
- **A market maker in a simulator isn't a trading business.** The result depends on
  an assumed rebate, and nobody reacts to our orders.
- **The symbol list came from the first training day**: its most active names with
  tight spreads.
- **Overlapping samples.** Several samples can share the same next move, so the
  sample count overstates the evidence.
- **Not every prediction could be traded.** Some moves come before an order sent on
  the prediction would arrive: 0.6% of samples on October 30 resolve within 20 µs.
- **The simulator's limits**: hidden orders are ignored, fees and delay are
  assumptions.
- **Laptop timings**, without pinned cores.
