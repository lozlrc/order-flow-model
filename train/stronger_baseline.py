"""Was the linear model given a fair chance?

    uv run python train/stronger_baseline.py build/20190730.bin build/20190830.bin \
        build/20191018.bin build/20191030.bin

Still logistic regression, but each signed feature may also saturate, and its
weight may depend on the spread, the depth and the pace of the market. Every term
keeps the bid/ask symmetry. Fitted on all files but the last and scored on the
last, which here is the validation day: this model was added after the test day
had been used, so it has no test score yet.
"""

import sys

import numpy as np

from recheck import interval, run
from train import DTYPE, SIGNED

BOOK, EVERYTHING = [0, 1, 2], list(range(SIGNED))


def terms(x: np.ndarray, use: list[int]) -> np.ndarray:
    a = x[:, use]
    s = np.tanh(3 * a)
    spread, depth, pace = x[:, 17:18], x[:, 18:19], x[:, 19:20]
    return np.hstack([a, s, s * (spread > 0), s * spread, s * np.tanh(depth), s * np.tanh(pace)]).astype(np.float64)


def fit(days: list[np.ndarray], use: list[int]) -> np.ndarray:
    """Newton's method with a little ridge; no early stopping, so no day to leak from."""
    w = np.zeros(6 * len(use))
    for _ in range(15):
        g, h = 10 * w, 10 * np.eye(len(w))
        for d in days:
            for i in range(0, len(d), 200_000):
                c = d[i : i + 200_000]
                t = terms(c["x"], use)
                p = 1 / (1 + np.exp(-np.clip(t @ w, -50, 50)))
                g += t.T @ (p - c["up"])
                h += (t * (p * (1 - p))[:, None]).T @ t
        step = np.linalg.solve(h, g)
        w -= step
        if step @ g < 1e-5:
            break
    return w


def main() -> None:
    days = [np.fromfile(p, DTYPE) for p in sys.argv[1:]]
    test = days[-1]
    flip = 1 - 2.0 * test["up"]
    loss = {k: np.logaddexp(0, run(f, test["x"]) * flip)
            for k, f in (("linear + flow", "linear_book_flow"), ("network + flow", "network_book_flow"))}
    for name, use in (("richer linear, book", BOOK), ("richer linear + flow", EVERYTHING)):
        w = fit(days[:-1], use)
        loss[name] = np.logaddexp(0, np.concatenate(
            [terms(test["x"][i : i + 200_000], use) @ w for i in range(0, len(test), 200_000)]) * flip)
    for k, v in loss.items():
        print(f"{k:22s} {v.mean():.5f}")
    one = np.ones(len(test))
    for base, better in (("linear + flow", "richer linear + flow"), ("richer linear, book", "richer linear + flow"),
                         ("richer linear + flow", "network + flow")):
        gain = loss[base] - loss[better]
        lo, hi = interval(gain, one, test["ts"], 30)
        by = np.bincount(test["symbol"], gain, 40)
        print(f"{better} over {base}: {gain.mean():+.5f}  [{lo:+.5f}, {hi:+.5f}]  better in {(by > 0).sum()} symbols")
    gap = loss["linear + flow"].mean() - loss["network + flow"].mean()
    print(f"share of the network's lead it closes: {(loss['linear + flow'].mean() - loss['richer linear + flow'].mean()) / gap:.0%}")


if __name__ == "__main__":
    main()
