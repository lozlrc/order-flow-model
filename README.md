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

Seven full NASDAQ days, 2.2 billion messages, 40 active stocks and ETFs. Models were
fitted on three days in 2019 (July 30, August 30, October 18), and every choice was
made on a fourth (October 30). They were then scored on days they had never seen. The
[plan for the two latest](TEST_PLAN_2.md), with the models and cut-offs, was pushed
before either file was unpacked, and each day was scored once.

| question | Dec 30, 2019 | Aug 13, 2021 | verdict |
|---|---|---|---|
| Does the network beat a fair linear model? | yes | yes | **yes** |
| Do order flows over 1 and 10 ms help? | yes | yes | **yes** |
| Does it beat boosted trees, [added later](TEST_PLAN_3.md)? | no | no | **no**, but it is about 100 times faster |
| Does a market maker lose less after a fill than with queue imbalance? | just missed | yes | **mixed** |
| ... and less than with the fair linear model? | no | no | **no** |

**In short: the predictions hold up, 22 months later too. The better prediction has
not been shown to make a better market maker than a good linear model does.**

### Does order flow predict the next move?

The target is the direction of the next midpoint move, whenever it comes. Log loss,
with every price move weighted equally however many samples it has; lower is better:

| model | Dec 30, 2019 | Aug 13, 2021 | right direction |
|---|---:|---:|---:|
| queue imbalance only | 0.6268 | 0.6498 | 61.6%, 60.7% |
| linear | 0.6140 | 0.6381 | 62.3%, 61.4% |
| richer linear: can saturate and react to the spread, depth and pace | 0.6017 | 0.6261 | 62.9%, 61.9% |
| network, 32 and 16 units | 0.5954 | 0.6194 | 63.2%, 62.2% |
| **network with 1 and 10 ms flows** | **0.5836** | **0.6056** | **63.4%, 62.6%** |

| log loss saved | Dec 30, 2019 | Aug 13, 2021 |
|---|---:|---:|
| network over richer linear | 0.0063 (0.0056 to 0.0073), 39 of 39 symbols | 0.0068 (0.0055 to 0.0076), 36 of 38 |
| 1 and 10 ms flows, in the network | 0.0117 (0.0105 to 0.0127), 39 of 39 | 0.0138 (0.0129 to 0.0146), 38 of 38 |

- **The fair opponent matters.** Against the plain linear model the network's lead is
  three times as large. Most of that was the linear model being too simple.
- **No sign of going stale.** The network's lead is as large in August 2021 as it was
  on October 30, 2019. All models lose some accuracy; 2021 is harder for each of them.
- **The very recent past is worth more than the network is.** Adding two memories of
  1 and 10 ms helps about twice as much as going from the richer linear model to the
  network.
- Intervals are 95%, resampling half hours across all symbols at once. They cover luck
  within a day. Two days agreeing says more than either interval.

### Do boosted trees do better?

Yes. Gradient-boosted trees are the usual strong opponent for this kind of data, and
they were added after the second test, tuned on October 30 only and scored once under
[their own plan](TEST_PLAN_3.md). Both days had already scored the other models, so this
is weaker evidence than two unopened days. Log loss, each move once:

| model | Dec 30, 2019 | Aug 13, 2021 | one prediction |
|---|---:|---:|---:|
| richer linear | 0.6017 | 0.6261 | 136 ns |
| network | 0.5954 | 0.6194 | about 0.1 µs |
| **trees, same 20 inputs** | **0.5914** | **0.6160** | about 9 µs |
| network with 1 and 10 ms flows | 0.5836 | 0.6056 | about 0.1 µs |
| **trees with 1 and 10 ms flows** | **0.5726** | **0.5925** | about 12 µs |

- **The trees win everywhere that matters for accuracy**: both days, both sets of inputs,
  and at least 38 symbols each time.
- **The network keeps about two thirds of what the trees gain** over the richer linear
  model (61% and 67%), for roughly a hundredth of the time. The trees' figure averages
  each sample with its mirror image; without that it is about half as long.
- The trees have not been tried in the market maker, and smaller, cheaper trees have not
  been compared at the network's speed.

### What does it cost?

| | model alone | whole path, full day |
|---|---:|---:|
| linear | 16 ns | 147 ns |
| richer linear | 136 ns | 236 ns |
| network | 109 ns | 174 ns |
| network with 1 and 10 ms flows | 114 ns | 210 ns |

"Model alone" is the median over 50 passes of 59,475 real inputs already in cache.
"Whole path" replays July 30 in full, 29.7M predictions, and divides all the extra time
by the number of predictions: keeping the flows up to date, computing the features and
running the model. Those are medians of five rounds on a laptop that was busy with other
work, and repeat runs differ by tens of nanoseconds (the network measured 241 ns in an
earlier run), so read them as "150 to 250 ns" and not as a ranking.

The richer linear model costs more than the network because of its 19 calls to `tanh`,
which nobody has tried to speed up. The fast flows are nearly free for the network.

### Does a market maker do better?

The engine's market maker quotes 100 shares a side in every symbol and steps back
from the side the signal is against. Only the signal changes. Cut-offs were set on
October 30 so that every signal trades the same volume there. The simulator charges
for real queue position, $0.0030 a share to take and pays $0.0020 to add (assumed
fees). Orders take 20 µs to arrive and fills 20 µs to be reported; market data is
assumed to arrive instantly.

Price move in the second after a fill, in cents a share. Negative means the price
went against the maker:

| signal | Dec 30, 2019 | Aug 13, 2021 |
|---|---:|---:|
| none | -0.274 | -0.262 |
| queue imbalance | -0.056 | -0.053 |
| linear | +0.058 | +0.027 |
| richer linear | +0.078 | +0.005 |
| network | +0.024 | +0.021 |
| network with 1 and 10 ms flows | +0.020 | +0.046 |

| the planned comparisons | Dec 30, 2019 | Aug 13, 2021 |
|---|---:|---:|
| network minus queue imbalance | +0.080 (-0.0004 to +0.147) | +0.074 (+0.035 to +0.122) |
| network minus richer linear | -0.054 (-0.118 to +0.008) | +0.016 (-0.032 to +0.055) |

- **Any order flow model beats queue imbalance on both days**, and any signal beats
  none. For the network the first day's interval dips just below zero, which the plan
  counts as a miss.
- **Among the models, predicting better didn't trade better.** Which one comes first
  changes from day to day.
- **P&L isn't settled.** Every model earned more than queue imbalance on both days
  ($3,305 to $6,779 against $2,234 and $2,389), and would have made money without the
  rebate. But on October 30 every signal lost money without it, and most of the
  intervals on the differences include zero. Three days can't tell.
- Intervals resample symbols and half hours together, because symbols share shocks.

### The first test

The first test, on January 30, 2020, found the network ahead of the plain linear model
in all 39 symbols. A review afterwards found that its market maker could break its own
position limit, that its linear model was too weak an opponent, and that its samples
leaned towards slow markets. [What was published, and each
correction](FIRST_TEST.md), is kept as it was. The second test exists because of it.

## How it works

**Features** ([features.hpp](src/features.hpp)). Twenty-six numbers per symbol, each
updated in constant time from the engine's hooks: queue imbalance at the best
price and over five levels, and four kinds of signed volume (best-level order flow
imbalance as defined by Cont, Kukanov and Stoikov, trades, adds, cancels), each
remembered over 0.1, 1 and 10 seconds. Six more keep order flow, trades and price
moves over 1 and 10 ms; only the fast network reads those. Volumes are measured against the typical
size at the best price, so one model serves every symbol.

**No looking ahead.** Features are frozen when the sample is taken, and the label
is filled in later, when the price actually moves. A training sample whose label
only becomes known after the training period is dropped.

**Symmetry.** Swap bid and ask and the signed features flip, so the prediction
should too. The linear models have no intercept, so they must. The network is shown
every sample both ways round.

**Inference** ([model.hpp](src/model.hpp)). The network is 20-32-16-1 with ReLU
(26 inputs with the fast flows), about 1,200 weights, run by 40 lines of portable SIMD with no libraries.

**Tests** (`make test`, with address and undefined-behaviour checks). Features are
compared with a recomputation from the full event history at 6,536 points, and
with the mirrored book. The C++ models match the Python ones to 2e-6 on real inputs.

## Run it

```
git clone --recurse-submodules https://github.com/lozlrc/order-flow-model
make && make test

# 24 GB compressed, 56 GB unpacked
for f in 07302019.NASDAQ_ITCH50 08302019.NASDAQ_ITCH50 S101819-v50.txt \
         10302019.NASDAQ_ITCH50 12302019.NASDAQ_ITCH50 S081321-v50.txt; do scripts/fetch_day.sh $f.gz; done

build/extract data/07302019.NASDAQ_ITCH50 build/20190730.bin
build/extract data/08302019.NASDAQ_ITCH50 build/20190830.bin
build/extract data/S101819-v50.txt        build/20191018.bin
build/extract data/10302019.NASDAQ_ITCH50 build/20191030.bin
build/extract data/12302019.NASDAQ_ITCH50 build/20191230.bin
build/extract data/S081321-v50.txt        build/20210813.bin

# score the committed models, as in the second test
uv run python train/second_test.py predict build/20191230.bin build/20210813.bin
build/trade score data/12302019.NASDAQ_ITCH50 build/20191230.tsv
build/trade score data/S081321-v50.txt build/20210813.tsv
uv run python train/second_test.py trade build/20191230.tsv build/20210813.tsv

# boosted trees: fit (about 12 minutes), score, time
uv run --with scikit-learn python train/trees.py final
uv run --with scikit-learn python train/third_test.py build/20191230.bin build/20210813.bin
make build/bench_trees && build/bench_trees build/trees_check.bin

# or fit and choose again: three days to fit, October 30 to choose
D="build/20190730.bin build/20190830.bin build/20191018.bin build/20191030.bin"
uv run python train/fit_second.py $D
uv run python train/stronger_baseline.py $D
build/trade choose data/10302019.NASDAQ_ITCH50 > models/cutoffs.txt
build/bench data/07302019.NASDAQ_ITCH50
```

`train/train.py` fits the plain linear model and the 20-input network. Given
several days it tests on the last; the first test's trading code is at commit 763be48.

## What this doesn't show

- **Two test days, three with the first test's.** They agree on prediction, which is
  encouraging and not a track record.
- **A market maker in a simulator isn't a trading business.** Nobody reacts to our
  orders, and the fees are assumptions.
- **The symbol list came from the first training day**: its most active names with
  tight spreads.
- **Overlapping samples.** Several samples can share the same next move, so the
  sample count overstates the evidence.
- **Not every prediction could be traded.** Some moves come before an order sent on
  the prediction would arrive: 0.6% of samples on October 30 resolve within 20 µs.
- **The simulator's limits**: hidden orders are ignored, market data arrives
  instantly, and the delay is an assumption.
- **Laptop timings**, without pinned cores.
