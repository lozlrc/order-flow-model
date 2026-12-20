"""Write real inputs and what each exported model should answer, worked out in
double precision from the exported text files, for tests/test_model.cpp.

    uv run python train/parity.py build/20191030.bin
"""

import sys

import numpy as np

from recheck import run
from stronger_baseline import EVERYTHING, terms
from train import DTYPE

d = np.fromfile(sys.argv[1], DTYPE)
x = d["x"][np.random.default_rng(0).choice(len(d), 200, replace=False)]
w = np.loadtxt("models/linear_richer.txt").T.reshape(-1)
names = ["linear_book_flow", "network_book_flow", "imbalance_only", "network_book", "network_fast"]
want = [run(n, x.astype(np.float64)) for n in names] + [terms(x.astype(np.float64), EVERYTHING) @ w]
with open("tests/parity.txt", "w") as f:
    print(len(x), file=f)
    for r in range(len(x)):
        print(*(f"{v:.9g}" for v in x[r]), *(f"{a[r]:.9g}" for a in want), file=f)
