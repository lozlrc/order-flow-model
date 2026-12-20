"""Fit the two models the second test adds, on the same days as the first ones.

    uv run python train/fit_second.py build/20190730.bin build/20190830.bin \
        build/20191018.bin build/20191030.bin

models/linear_richer.txt   logistic regression that can saturate and react to the
                           spread, depth and pace (stronger_baseline.py)
models/network_fast.txt    the same 32-16 network with the 1 and 10 ms flows added

The last file decides when the network stops and which of three seeds is kept.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from stronger_baseline import EVERYTHING, fit as fit_logistic, terms
from train import DTYPE, IS_SIGNED, N, Net, export, fit


def main() -> None:
    days = [np.fromfile(p, DTYPE) for p in sys.argv[1:]]
    valid = days.pop()
    w = fit_logistic(days, EVERYTHING)
    with open("models/linear_richer.txt", "w") as f:
        for row in w.reshape(6, -1).T:  # one line per feature, its six weights
            print(*(f"{v:.9g}" for v in row), file=f)
    z = np.concatenate([terms(valid["x"][i : i + 200_000], EVERYTHING) @ w for i in range(0, len(valid), 200_000)])
    print(f"richer linear: {np.logaddexp(0, z * (1 - 2.0 * valid['up'])).mean():.5f} on {Path(sys.argv[-1]).stem}")

    x, y = np.concatenate([d["x"] for d in days]), np.concatenate([d["up"] for d in days])
    shift = np.where(IS_SIGNED, 0.0, x.mean(0, dtype=np.float64))
    scale = np.sqrt(sum(((c - shift) ** 2).sum(0) for c in np.array_split(x, 40)) / len(x))
    for a in (x, valid["x"]):
        for c in np.array_split(a, 40):
            c[:] = (c - shift) / scale
    x, y = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    xv, yv = torch.from_numpy(valid["x"].copy()), torch.from_numpy(valid["up"].astype(np.float32))
    best = None
    for seed in range(3):
        torch.manual_seed(seed)
        m = Net(list(range(N)))
        loss = fit(m, x, y, xv, yv, seed=seed)
        print(f"network with fast flows, seed {seed}: {loss:.5f}")
        if best is None or loss < best[0]:
            best = (loss, m)
    export(Path("models/network_fast.txt"), best[1], scale, shift)


if __name__ == "__main__":
    main()
