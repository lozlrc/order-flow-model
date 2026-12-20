"""Score the second test. Nothing is fitted and nothing is chosen here.

    uv run python train/second_test.py predict build/20191230.bin
    uv run python train/second_test.py trade build/20191230.tsv
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from recheck import interval, run
from stronger_baseline import EVERYTHING, terms
from train import DTYPE, auc

FILES = {"imbalance": "imbalance_only", "linear": "linear_book_flow", "network": "network_book_flow", "network_fast": "network_fast"}
PREDICT = [("linear", "network"), ("richer_linear", "network"), ("network", "network_fast"), ("richer_linear", "network_fast")]
TRADE = [("imbalance", "linear"), ("imbalance", "richer_linear"), ("imbalance", "network"), ("imbalance", "network_fast"),
         ("richer_linear", "network"), ("network", "network_fast")]


def predict(path: str) -> None:
    d = np.fromfile(path, DTYPE)
    w = np.loadtxt("models/linear_richer.txt").T.reshape(-1)
    score = {k: run(f, d["x"]) for k, f in FILES.items()}
    score["richer_linear"] = np.concatenate([terms(d["x"][i : i + 200_000], EVERYTHING) @ w for i in range(0, len(d), 200_000)])
    loss = {k: np.logaddexp(0, s * (1 - 2.0 * d["up"])) for k, s in score.items()}
    move = d["symbol"].astype(np.uint64) << np.uint64(50) | d["moved_at"]
    _, which, count = np.unique(move, return_inverse=True, return_counts=True)
    once = 1 / count[which]
    seen = np.bincount(d["symbol"], minlength=40) > 0
    print(f"{Path(path).stem}: {len(d):,} samples of {len(count):,} price moves, {seen.sum()} symbols")
    for k in ("imbalance", "linear", "richer_linear", "network", "network_fast"):
        print(f"  {k:14s} log loss {loss[k].mean():.4f}  each move once {np.average(loss[k], weights=once):.4f}  "
              f"accuracy {((score[k] > 0) == d['up']).mean():.1%}  AUC {auc(score[k], d['up']):.3f}")
    for base, better in PREDICT:
        for label, weight in (("every sample", np.ones(len(d))), ("each move once", once)):
            gain = (loss[base] - loss[better]) * weight
            lo, hi = interval(gain, weight, d["ts"], 30)
            by = np.bincount(d["symbol"], gain, 40)[seen]
            print(f"  {better:12s} over {base:13s} {label:14s} {gain.sum() / weight.sum():+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
                  f"better in {(by > 0).sum()} of {seen.sum()}")


def trade(path: str) -> None:
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    symbols = sorted({r["symbol"] for r in rows})
    blocks = 1 + max(int(r["half_hour"]) for r in rows)
    cell = defaultdict(lambda: np.zeros((len(symbols), blocks)))
    for r in rows:
        at = symbols.index(r["symbol"]), int(r["half_hour"])
        for k in ("pnl", "shares", "maker_shares", "markout", "marked"):
            cell[r["signal"], k][at] = float(r[k])
    signals = list(dict.fromkeys(r["signal"] for r in rows))
    for s in signals:
        cell[s, "no_rebate"] = cell[s, "pnl"] - 0.0020 * cell[s, "maker_shares"]
    measures = {"P&L per share": ("pnl", "shares"), "without the rebate": ("no_rebate", "shares"), "price move after a fill": ("markout", "marked")}
    print(f"{Path(path).stem}: cents per share")
    print(f"  {'signal':14s} {'shares':>10s} {'P&L $':>8s}" + "".join(f" {m:>24s}" for m in measures))
    for s in signals:
        print(f"  {s:14s} {cell[s, 'shares'].sum():10,.0f} {cell[s, 'pnl'].sum():8,.0f}"
              + "".join(f" {100 * cell[s, a].sum() / cell[s, b].sum():24.3f}" for a, b in measures.values()))
    # Symbols share shocks and half hours share moods: resample both at once.
    rng = np.random.default_rng(1)
    rs = np.stack([np.bincount(rng.integers(0, len(symbols), len(symbols)), minlength=len(symbols)) for _ in range(4000)]).astype(float)
    rb = np.stack([np.bincount(rng.integers(0, blocks, blocks), minlength=blocks) for _ in range(4000)]).astype(float)

    def drawn(m: np.ndarray) -> np.ndarray:
        return np.einsum("ds,sb,db->d", rs, m, rb, optimize=True)

    for base, better in TRADE:
        print(f"  {better} minus {base}")
        for name, (a, b) in measures.items():
            point = 100 * (cell[better, a].sum() / cell[better, b].sum() - cell[base, a].sum() / cell[base, b].sum())
            d = 100 * (drawn(cell[better, a]) / drawn(cell[better, b]) - drawn(cell[base, a]) / drawn(cell[base, b]))
            lo, hi = np.quantile(d, [0.025, 0.975])
            print(f"    {name:24s} {point:+.3f}  [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    for p in sys.argv[2:]:
        {"predict": predict, "trade": trade}[sys.argv[1]](p)
