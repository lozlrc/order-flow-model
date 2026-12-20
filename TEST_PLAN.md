# Test plan

Written on 2026-12-20, before any of the four new days was opened. Results are
added to the README afterwards, whatever they are.

## Days

| day | used for |
|---|---|
| 2019-07-30, 2019-08-30, 2019-10-18 | fitting |
| 2019-10-30 | every choice: when to stop training, which seed, trading cut-offs |
| 2020-01-30 | one final score |

The first day has been looked at already, and shaped the features and the model
size. Nothing about features, model sizes, learning rate or symbols changes now.
BBT changed its name in December 2019, so the last day has 39 symbols.

## Main questions, all on 2020-01-30

1. **Does order flow add to the state of the book?** Log loss saved by "book +
   flow" over "book", for the linear model and for the network.
2. **Does the network beat the linear model?** Log loss saved, both with flow.

Each with a 95% interval from resampling five-minute blocks across all symbols,
and the number of symbols that improve. An interval that includes zero is a no.

3. **Does a market maker do better?** Same simulator, 9:45 to 15:45, cut-offs
   picked by P&L on 2019-10-30. Reported: price move one second after a fill and
   P&L per share, against queue imbalance, with an interval from resampling
   symbols. Also at equal activity: for each model, the cut-off whose volume on
   2019-10-30 was closest to that of the chosen queue imbalance cut-off.

## Side question

4. **How fast does a model go stale?** Models fitted on 2019-07-30 alone, scored
   on each later day.

A model that loses on the test day stays in the table. There is no second try on
2020-01-30: anything changed after seeing it would need another unseen day.

## What happened

Run once on 2026-12-20, as planned. (1) Yes, for both models. (2) Yes, in every
symbol. (3) Fewer bad fills for both models; higher P&L per share for the network
at its own cut-off, not clearly so at equal volume. (4) Slowly. Numbers are in the
README and `models/results.json`.

## Afterwards

A review the same day found a bug in the trading comparison and two weaknesses in
how question 1 was asked; see Corrections in the README. January 30, 2020 has not
been used to fit or choose anything since. The corrected trading test and the
stronger linear model need a new unseen day.
