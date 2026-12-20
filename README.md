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

**One trading day so far**: NASDAQ, 07/30/2019, 282M messages, 40 active stocks
and ETFs. Models are fitted on 9:45 to 13:15, every choice is made on 13:15 to
14:15, and the numbers below come from 14:15 to 15:50. One day can show what a
prediction costs and whether it holds for the rest of that day. It can't show
that it holds next month, and the trading results in particular are small samples.

### Does order flow help?

The target is the direction of the next midpoint move, whenever it comes (half
come within 3 seconds). Scored on 586,886 samples:

| model | log loss | accuracy | AUC |
|---|---:|---:|---:|
| always 50/50 | 0.6931 | 50.0% | 0.500 |
| queue imbalance only | 0.6457 | 62.6% | 0.675 |
| linear, book as it looks now | 0.6447 | 62.6% | 0.676 |
| linear, book + order flow | 0.6411 | 63.2% | 0.683 |
| network, book as it looks now | 0.6438 | 62.5% | 0.676 |
| **network, book + order flow** | **0.6373** | **63.5%** | **0.688** |

- **Most of the signal is already in the queue sizes.** That is the known result,
  and a fair baseline has to include it.
- **How the book got here adds to it.** Adding flow features improves the linear
  model in 31 of 40 symbols and the network in 33.
- **The network uses flow better than the linear model**: lower loss in 34 of 40
  symbols, 0.0037 on average, 95% interval 0.0031 to 0.0044. The interval
  resamples five-minute blocks across all symbols at once, because samples
  seconds apart aren't independent, and neither are SPY and QQQ.

### What does it cost?

The full day replayed with one thing added at a time: seven rounds, order rotated,
medians. Every book update in the 40 symbols gets a prediction, 29.7M in all.

| | engine speed | total cost per prediction |
|---|---:|---:|
| engine alone | 14.0 M msgs/s | |
| + keep the flows up to date | 12.8 M msgs/s | 67 ns |
| + compute the 20 features | 11.9 M msgs/s | 120 ns |
| + linear model | 11.0 M msgs/s | 187 ns |
| + neural network (instead) | 10.3 M msgs/s | 241 ns |

On their own, with inputs already in cache, the linear model takes 13 ns and the
network 90 ns. **The features cost more than the model.** The first version took
447 ns: keeping the network's sums in SIMD registers, and replacing a logarithm in
each feature with a square root, removed almost half with no loss on validation.
Runs vary by about 5%, or 30 ns a prediction, so small steps in this table are rough.

### Does a market maker do better?

The engine's market maker quotes 100 shares a side in all 40 symbols and steps
back from the side the signal is against. Only the signal changes. The simulator
charges for real queue position, 20 µs of delay each way, $0.0030 a share to take
and pays $0.0020 to add (assumed fees). Each signal's cut-off was picked by P&L on
the validation hour, then run once:

| signal | shares | P&L | P&L per share | price move 1 s after a fill |
|---|---:|---:|---:|---:|
| none | 1,757,110 | $148 | 0.01¢ | -0.24¢ |
| queue imbalance | 331,142 | $753 | 0.23¢ | -0.04¢ |
| linear model | 368,202 | $1,099 | 0.30¢ | +0.01¢ |
| neural network | 519,794 | $890 | 0.17¢ | -0.09¢ |

- **Any signal beats none.** Without one, the price moves 0.24¢ against the maker
  in the second after a fill, more than the rebate pays back.
- **The models avoid more bad fills than queue imbalance does.** At about the same
  volume (280,000 shares), the price moves -0.03¢ after a fill with queue
  imbalance, +0.07¢ with the linear model and +0.06¢ with the network.
- **The better predictor did not make more money.** The network predicts best, but
  the linear model earned more per share here. Ninety minutes is too short to rank
  them: the linear model beats queue imbalance in 26 of 40 symbols, the network in
  21. Most of the profit at every setting is the assumed rebate.

## How it works

**Features** ([features.hpp](src/features.hpp)). Twenty numbers per symbol, each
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
with the mirrored book. The C++ models match the Python ones to 4e-7 on real inputs.

## Run it

```
git clone --recurse-submodules https://github.com/lozlrc/order-flow-model
make && make test

scripts/fetch_day.sh 07302019.NASDAQ_ITCH50.gz   # 3.4 GB, 8 GB unpacked

build/extract data/07302019.NASDAQ_ITCH50 build/20190730.bin
uv run python train/train.py build/20190730.bin
build/bench data/07302019.NASDAQ_ITCH50
build/trade data/07302019.NASDAQ_ITCH50
```

`train.py` takes several days as well. It then trains on the early ones and tests
on the last, which is the experiment this needs next.

## What this doesn't show

- **One day.** No claim about other days, let alone profitability.
- **The symbol list was chosen with the whole day in view**: the most active names
  with tight spreads.
- **Overlapping samples.** Several samples can share the same next move. The
  intervals allow for it; the sample count overstates the evidence.
- **The simulator's limits**: nobody reacts to our orders, hidden orders are
  ignored, fees and delay are assumptions.
- **Laptop timings**, without pinned cores.
