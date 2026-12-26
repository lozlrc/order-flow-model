"""Network against boosted trees on the two test days. Nothing is fitted or chosen here.

    uv run --with scikit-learn python train/third_test.py build/20191230.bin build/20210813.bin
"""

import sys
from pathlib import Path

import joblib
import numpy as np

from recheck import interval, run
from stronger_baseline import EVERYTHING, terms
from train import DTYPE, auc
from trees import score

PAIRS = [("trees", "network"), ("trees_fast", "network_fast"), ("richer_linear", "trees"), ("richer_linear", "network")]


def main() -> None:
    w = np.loadtxt("models/linear_richer.txt").T.reshape(-1)
    for path in sys.argv[1:]:
        d = np.fromfile(path, DTYPE)
        z = {"network": run("network_book_flow", d["x"]), "network_fast": run("network_fast", d["x"])}
        z["richer_linear"] = np.concatenate([terms(d["x"][i : i + 200_000], EVERYTHING) @ w for i in range(0, len(d), 200_000)])
        for name, k in (("trees", 20), ("trees_fast", 26)):
            z[name] = score(joblib.load(f"build/{name}.joblib"), d["x"][:, :k], True)
        loss = {k: np.logaddexp(0, s * (1 - 2.0 * d["up"])) for k, s in z.items()}
        move = d["symbol"].astype(np.uint64) << np.uint64(50) | d["moved_at"]
        _, which, count = np.unique(move, return_inverse=True, return_counts=True)
        once = 1 / count[which]
        seen = np.bincount(d["symbol"], minlength=40) > 0
        print(f"{Path(path).stem}: {len(d):,} samples of {len(count):,} price moves, {seen.sum()} symbols")
        for k in ("richer_linear", "network", "trees", "network_fast", "trees_fast"):
            print(f"  {k:14s} log loss {loss[k].mean():.4f}  each move once {np.average(loss[k], weights=once):.4f}  "
                  f"accuracy {((z[k] > 0) == d['up']).mean():.1%}  AUC {auc(z[k], d['up']):.3f}")
        for base, better in PAIRS:
            for label, weight in (("every sample", np.ones(len(d))), ("each move once", once)):
                gain = (loss[base] - loss[better]) * weight
                lo, hi = interval(gain, weight, d["ts"], 30)
                by = np.bincount(d["symbol"], gain, 40)[seen]
                print(f"  {better:12s} over {base:13s} {label:14s} {gain.sum() / weight.sum():+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
                      f"better in {(by > 0).sum()} of {seen.sum()}")


if __name__ == "__main__":
    main()
