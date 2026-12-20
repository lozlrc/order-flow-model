"""Write real test inputs and what each exported model should answer, computed in
double precision straight from the exported text files."""

import numpy as np

x = np.fromfile("build/parity_x.bin", "<f4").reshape(-1, 20)[:200]


def run(path, x):
    t = iter(open(path).read().split())
    n, k = int(next(t)), int(next(t))
    a = x[:, [int(next(t)) for _ in range(k)]].astype(np.float64)
    for layer in range(n):
        i, o = int(next(t)), int(next(t))
        m = np.array([float(next(t)) for _ in range(o * (i + 1))]).reshape(o, i + 1)
        a = a @ m[:, :-1].T + m[:, -1]
        if layer + 1 < n:
            a = np.maximum(a, 0)
    return a[:, 0]


names = ["linear_book_flow", "network_book_flow", "imbalance_only", "network_book"]
want = [run(f"models/{n}.txt", x) for n in names]
with open("tests/parity.txt", "w") as f:
    print(len(x), file=f)
    for r in range(len(x)):
        print(*(f"{v:.9g}" for v in x[r]), *(f"{w[r]:.9g}" for w in want), file=f)
