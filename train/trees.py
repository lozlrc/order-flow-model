"""Gradient-boosted trees on the same samples as the network.

    uv run --with scikit-learn python train/trees.py search 20 63 0.1 500 1500000
    uv run --with scikit-learn python train/trees.py final

scikit-learn's histogram trees, the method LightGBM made popular. As with the
network, fitted on July 30, August 30 and October 18, 2019, shown every sample both
ways round, and stopped on October 30. No other day is read here.
"""

import sys
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from train import DTYPE, IS_SIGNED

FIT = ["20190730", "20190830", "20191018"]
STOP = "20191030"


def day(name: str) -> np.ndarray:
    return np.fromfile(f"build/{name}.bin", DTYPE)


def swapped(x: np.ndarray) -> np.ndarray:
    return x * np.where(IS_SIGNED, 1, -1)[: x.shape[1]] * -1


def score(m, x: np.ndarray, both: bool) -> np.ndarray:
    """Log odds of an up move. With `both`, the average of the sample and its mirror image."""
    a = m.decision_function(x)
    return (a - m.decision_function(swapped(x))) / 2 if both else a


def losses(d: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Log loss with every sample equal, and with every price move equal."""
    v = np.logaddexp(0, z * (1 - 2.0 * d["up"]))
    move = d["symbol"].astype(np.uint64) << np.uint64(50) | d["moved_at"]
    _, which, count = np.unique(move, return_inverse=True, return_counts=True)
    return float(v.mean()), float(np.average(v, weights=1 / count[which]))


def fit(k: int, leaves: int, rate: float, least: int, rows: int | None, stop: np.ndarray, seed=0, most=1500):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for name in FIT:
        d = day(name)
        if rows:
            d = d[np.sort(rng.choice(len(d), rows // len(FIT), replace=False))]
        xs.append(d["x"][:, :k].copy())
        ys.append(d["up"].copy())
    x, y = np.concatenate(xs), np.concatenate(ys)
    x, y = np.concatenate([x, swapped(x)]), np.concatenate([y, 1 - y])
    m = HistGradientBoostingClassifier(learning_rate=rate, max_leaf_nodes=leaves, min_samples_leaf=least, max_iter=most,
                                       l2_regularization=1.0, early_stopping=True, n_iter_no_change=15, tol=1e-6,
                                       scoring="loss", random_state=seed)
    return m.fit(x, y, X_val=stop["x"][:, :k], y_val=stop["up"])


def export(m, path: str) -> None:
    """One line per node: input, cut, left child. The right child is the next one along,
    and a leaf has input -1 and its value. Cuts are rounded down to a 32-bit number, so
    a 32-bit input lands on the same side as it does in Python."""
    with open(path, "w") as f:
        print(len(m._predictors), f"{float(m._baseline_prediction.ravel()[0]):.9g}", file=f)
        for (tree,) in m._predictors:
            n, order, at = tree.nodes, [0], {0: 0}
            for i in order:  # grows as children are added, side by side
                if not n[i]["is_leaf"]:
                    for c in (int(n[i]["left"]), int(n[i]["right"])):
                        at[c] = len(order)
                        order.append(c)
            print(len(order), int(n["depth"].max()), file=f)
            for i in order:
                if n[i]["is_leaf"]:
                    print(-1, f"{n[i]['value']:.9g}", 0, file=f)
                else:
                    cut = np.float32(n[i]["num_threshold"])
                    if float(cut) > n[i]["num_threshold"]:
                        cut = np.nextafter(cut, np.float32(-np.inf))
                    print(int(n[i]["feature_idx"]), f"{cut:.9g}", at[int(n[i]["left"])], file=f)


def check(d: np.ndarray) -> None:
    """Real inputs and Python's answers, for src/bench_trees.cpp."""
    x = d["x"][np.random.default_rng(0).choice(len(d), 20_000, replace=False)]
    z = [score(joblib.load(f"build/{n}.joblib"), x[:, :k], True).astype("<f4")[:, None] for k, n in ((20, "trees"), (26, "trees_fast"))]
    np.hstack([x, *z]).astype("<f4").tofile("build/trees_check.bin")


def final() -> None:
    """All of the fitting days. Of two tree sizes, the one that does better on October 30 is kept."""
    valid = day(STOP)
    for k, name in ((20, "trees"), (26, "trees_fast")):
        best = None
        for leaves in (63, 127):
            t = time.time()
            m = fit(k, leaves, 0.1, 3000, None, valid)
            each, once = losses(valid, score(m, valid["x"][:, :k], True))
            print(f"{name:10s} {leaves:3d} leaves: {m.n_iter_:4d} trees, {STOP} every sample {each:.5f} each move {once:.5f}  ({time.time() - t:.0f}s)", flush=True)
            if best is None or each < best[0]:
                best = (each, m)
        joblib.dump(best[1], f"build/{name}.joblib")
        export(best[1], f"models/{name}.txt")
    check(valid)


def main() -> None:
    if sys.argv[1] == "final":
        return final()
    k, leaves, rate, least, rows = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    t, valid = time.time(), day(STOP)
    quick = valid[np.sort(np.random.default_rng(9).choice(len(valid), 400_000, replace=False))]
    m = fit(k, leaves, rate, least, rows, quick)
    out = [losses(valid, score(m, valid["x"][:, :k], both)) for both in (False, True)]
    print(f"{k} features, {leaves:3d} leaves, rate {rate}, least {least}: {m.n_iter_:4d} trees, "
          f"{STOP} every sample {out[0][0]:.5f} each move {out[0][1]:.5f} | averaged with mirror {out[1][0]:.5f} {out[1][1]:.5f}  ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
