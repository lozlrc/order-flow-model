# Third test: boosted trees

Written before any tree model was scored on a test day. The network has only beaten
logistic regression so far. Gradient-boosted trees are the usual stronger opponent for
tables of numbers like these, so this asks how it does against them.

## These days have been used before

December 30, 2019 and August 13, 2021 already scored the other models in the second
test, and those results were known when this was written. No network is changed here,
and nothing about the trees was chosen by looking at either day. Still, this is weaker
evidence than days nobody had opened. It is an added opponent, not a new forecast.

## What is frozen

The trees get what the network got: the same samples from July 30, August 30 and
October 18, 2019, the same inputs, every sample shown both ways round, and October 30
to decide when to stop. They are scikit-learn's histogram trees, the method LightGBM
made popular.

Six settings were tried on 1.2 million training samples, and two tree sizes on all of
them, always judged on October 30. A prediction is the average of the sample and its
mirror image, which did slightly better there. That is a little more help than the
network gets.

| name | inputs | compared with |
|---|---|---|
| trees | the 20 the network reads | network |
| trees_fast | those and the 1 and 10 ms flows | network_fast |

## Questions

Log loss with each price move counted once, and 95% intervals from resampling half
hours, as in the second test.

1. **Which predicts better on the same inputs?** trees against network, and trees_fast
   against network_fast. One is better if the interval leaves out zero in its favour on
   both days. On one day only is mixed. Anything else is no clear difference.
2. **What does it cost?** Nanoseconds for one prediction in C++, both models timed in
   the same run on 20,000 real inputs from October 30. The trees are run two ways, eight
   at once and one by one, and the faster counts.

Also reported, without a verdict: trees against the richer logistic regression, every
sample weighted equally, accuracy and AUC.

## What October 30 showed, for comparison

It was used for choices, so these are hopes, not results. Log loss, each move once:
richer logistic regression 0.6114, network 0.6049, trees 0.6009 (209 trees of 127
leaves); network_fast 0.5938, trees_fast 0.5842 (270 trees). The trees were ahead.

## Commands

```
uv run --with scikit-learn python train/trees.py final
uv run --with scikit-learn python train/third_test.py build/20191230.bin build/20210813.bin
make build/bench_trees && build/bench_trees build/trees_check.bin
```

## What happened

Run on 2026-12-26, each day once, after the plan and the models were committed. Log
loss saved by the trees, each move once:

| | Dec 30, 2019 | Aug 13, 2021 |
|---|---:|---:|
| trees over network | 0.0040 (0.0036 to 0.0044), 38 of 39 symbols | 0.0034 (0.0031 to 0.0036), 38 of 38 |
| trees_fast over network_fast | 0.0110 (0.0105 to 0.0116), 39 of 39 | 0.0131 (0.0127 to 0.0135), 38 of 38 |

1. **The trees predict better**, on both days and with both sets of inputs. With every
   sample weighted equally the lead is smaller and still clear.
2. **They cost far more.** About 9 microseconds for a prediction as scored, against
   about 0.1 for the network. Without the mirror image it is about half that.

Full output is in `models/third_test.txt`.
