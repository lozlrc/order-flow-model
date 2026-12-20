"""Score the exported models again without refitting anything, in two ways the
first write-up didn't.

    uv run python train/recheck.py build/20191030.bin build/20200130.bin

Samples are taken every 250 ms, so a price that sits still for a minute yields
hundreds of samples that all share one label. "Each move once" gives every price
move the same weight however long it took; "first sample" keeps only the earliest
sample before each move.
"""

import sys
from pathlib import Path

import numpy as np

from train import DTYPE

MODELS = {"linear, book": "linear_book", "linear, book + flow": "linear_book_flow",
          "network, book": "network_book", "network, book + flow": "network_book_flow"}
PAIRS = [("flow, in the linear model", "linear, book", "linear, book + flow"),
         ("flow, in the network", "network, book", "network, book + flow"),
         ("network over linear", "linear, book + flow", "network, book + flow")]


def run(name: str, x: np.ndarray) -> np.ndarray:
    t = iter((Path("models") / f"{name}.txt").read_text().split())
    n, k = int(next(t)), int(next(t))
    a = x[:, [int(next(t)) for _ in range(k)]]
    for layer in range(n):
        i, o = int(next(t)), int(next(t))
        m = np.array([float(next(t)) for _ in range(o * (i + 1))], np.float32).reshape(o, i + 1)
        a = a @ m[:, :-1].T + m[:, -1]
        if layer + 1 < n:
            a = np.maximum(a, 0)
    return a[:, 0].astype(np.float64)


def interval(num: np.ndarray, den: np.ndarray, ts: np.ndarray, minutes: int) -> tuple[float, float]:
    _, block = np.unique(ts // (minutes * 60 * 10**9), return_inverse=True)
    a, b = np.bincount(block, num), np.bincount(block, den)
    pick = np.random.default_rng(1).integers(0, len(a), (4000, len(a)))
    return tuple(np.quantile(a[pick].sum(1) / b[pick].sum(1), [0.025, 0.975]))


def main() -> None:
    for path in sys.argv[1:]:
        d = np.fromfile(path, DTYPE)
        loss = {k: np.logaddexp(0, run(f, d["x"]) * (1 - 2.0 * d["up"])) for k, f in MODELS.items()}
        move = d["symbol"].astype(np.uint64) << np.uint64(50) | d["moved_at"]
        _, which, count = np.unique(move, return_inverse=True, return_counts=True)
        order = np.lexsort((d["ts"], move))
        first = np.zeros(len(d))
        first[order[np.r_[True, np.diff(move[order]) != 0]]] = 1
        print(f"{Path(path).stem}: {len(d):,} samples of {len(count):,} price moves")
        for label, w in (("every sample", np.ones(len(d))), ("each move once", 1 / count[which]), ("first sample", first)):
            for what, base, better in PAIRS:
                gain = (loss[base] - loss[better]) * w
                lo, hi = interval(gain, w, d["ts"], 30)
                by, seen = np.bincount(d["symbol"], gain, 40), np.bincount(d["symbol"], minlength=40) > 0
                print(f"  {label:15s} {what:26s} {gain.sum() / w.sum():+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
                      f"better in {(by[seen] > 0).sum()} of {seen.sum()}")


if __name__ == "__main__":
    main()
