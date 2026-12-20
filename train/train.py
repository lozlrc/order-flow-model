"""Train and score the models.

    uv run python train/train.py build/20190730.bin

With one day, the split is by clock time: early for fitting, middle for every
choice, late for the one final score. With several days (files named by date) it
is by day: the last is the test, the one before it validation. Then it also asks
how a model fitted on the first day alone holds up on later ones.

A sample whose label is only known after its part ends is dropped, so nothing
about a later part leaks into an earlier one.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

FEATURES = (
    ["imbalance", "micro", "deep_imbalance"]
    + [f"{f}_{t}" for f in ("ofi", "trades", "adds", "cancels") for t in ("100ms", "1s", "10s")]
    + ["momentum_1s", "momentum_10s", "log_spread", "log_depth", "pace"]
    + [f"{f}_{t}" for f in ("ofi", "trades", "momentum") for t in ("1ms", "10ms")]
)
N = len(FEATURES)
UNSIGNED = [17, 18, 19]
IS_SIGNED = np.array([i not in UNSIGNED for i in range(N)])
TWENTY = list(range(20))  # what the published models use
BOOK = [0, 1, 2, 17, 18, 19]  # what the book looks like now, no history of how it got there
DTYPE = np.dtype([("ts", "<u8"), ("moved_at", "<u8"), ("symbol", "<u2"), ("up", "i1"),
                  ("spread", "u1"), ("move", "<f4"), ("x", "<f4", (N,))])
HOUR = 3600 * 10**9


def load(paths: list[str]) -> dict[str, np.ndarray]:
    days = [np.fromfile(p, DTYPE) for p in paths]
    if len(days) == 1:
        d = days[0]
        a, b = 13 * HOUR + HOUR // 4, 14 * HOUR + HOUR // 4
        return {
            "train": d[(d["moved_at"] < a)],
            "valid": d[(d["ts"] >= a) & (d["moved_at"] < b)],
            "test": d[(d["ts"] >= b)],
        }
    if len(days) == 2:
        sys.exit("two days is ambiguous: give one, or three or more")
    return {"train": np.concatenate(days[:-2]), "valid": days[-2], "test": days[-1]}


def mirror(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    y[:, IS_SIGNED] *= -1
    return y


class Linear(torch.nn.Module):
    """Logistic regression on the signed features. No intercept: with bid and
    ask swapped the answer has to swap too."""

    def __init__(self, use: list[int]):
        super().__init__()
        self.use = [i for i in use if IS_SIGNED[i]]
        self.w = torch.nn.Parameter(torch.zeros(len(self.use)))

    def forward(self, x):
        return x[:, self.use] @ self.w


class Net(torch.nn.Module):
    """A small ReLU network. The symmetry isn't built in; it is taught, by showing
    every sample both ways round."""

    def __init__(self, use: list[int], hidden=(32, 16)):
        super().__init__()
        self.use = use
        sizes = [len(use), *hidden, 1]
        layers: list[torch.nn.Module] = []
        for a, b in zip(sizes, sizes[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
        self.net = torch.nn.Sequential(*layers[:-1])

    def forward(self, x):
        return self.net(x[:, self.use]).squeeze(1)


def log_loss(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")


def fit(model, x, y, xv, yv, *, epochs=30, batch=8192, lr=2e-3, patience=4, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x))
        for i in range(0, len(x), batch):
            j = order[i : i + batch]
            xb, yb = x[j], y[j]
            xb, yb = torch.cat([xb, mirror(xb)]), torch.cat([yb, 1 - yb])
            opt.zero_grad()
            log_loss(model(xb), yb).mean().backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = log_loss(model(xv), yv).mean().item()
        if v < best - 1e-6:
            best, state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad == patience:
                break
    model.load_state_dict(state)
    return best


def auc(score: np.ndarray, y: np.ndarray) -> float:
    _, which, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[which]  # ties share their average rank
    n1 = y.sum()
    return float((rank[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def block_interval(diff: np.ndarray, ts: np.ndarray, minutes=5, draws=4000, seed=1) -> tuple[float, float]:
    """95% interval for a mean, resampling whole blocks of time across all
    symbols at once: samples seconds apart, or in SPY and QQQ, aren't independent."""
    _, block = np.unique(ts // (minutes * 60 * 10**9), return_inverse=True)
    total, count = np.bincount(block, diff), np.bincount(block)
    pick = np.random.default_rng(seed).integers(0, len(total), (draws, len(total)))
    means = total[pick].sum(1) / count[pick].sum(1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def export(path: Path, model, scale: np.ndarray, shift: np.ndarray) -> None:
    """Plain text, read by src/model.hpp: layer sizes, inputs, then weights that
    already include the input scaling."""
    if isinstance(model, Linear):
        layers = [(model.w.detach().numpy()[None, :].astype(np.float64), np.zeros(1))]
    else:
        layers = [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
                  for m in model.net if isinstance(m, torch.nn.Linear)]
    w, b = layers[0]
    s, m = scale[model.use], shift[model.use]
    layers[0] = (w / s, b - (w / s) @ m)
    with path.open("w") as f:
        print(len(layers), len(model.use), *model.use, file=f)
        for w, b in layers:
            print(*w.shape[::-1], file=f)
            for row, bias in zip(w, b):
                print(*(f"{v:.9g}" for v in (*row, bias)), file=f)


def going_stale(paths: list[str]) -> list[dict]:
    """Fit on the first day alone (stopping on the validation day), then score
    every other day. Compared with queue imbalance, also fitted on the first day."""
    first, valid = np.fromfile(paths[0], DTYPE), np.fromfile(paths[-2], DTYPE)
    shift = np.where(IS_SIGNED, 0.0, first["x"].mean(0, dtype=np.float64))
    scale = np.sqrt(((first["x"] - shift) ** 2).mean(0, dtype=np.float64))

    def prepare(d):
        return torch.from_numpy(((d["x"] - shift) / scale).astype(np.float32)), torch.from_numpy(d["up"].astype(np.float32))

    x, y = prepare(first)
    xv, yv = prepare(valid)
    models = {}
    for name, make in {"imbalance": lambda: Linear([0]), "linear": lambda: Linear(TWENTY),
                       "network": lambda: Net(TWENTY)}.items():
        torch.manual_seed(0)
        models[name] = make()
        fit(models[name], x, y, xv, yv)
    rows = []
    for p in paths[1:]:
        xt, yt = prepare(np.fromfile(p, DTYPE))
        with torch.no_grad():
            rows.append(dict(day=Path(p).stem, **{k: log_loss(m(xt), yt).mean().item() for k, m in models.items()}))
        r = rows[-1]
        print(f"  {r['day']}  imbalance {r['imbalance']:.5f}  linear {r['linear']:.5f}  network {r['network']:.5f}")
    return rows


def main() -> None:
    paths = sorted(sys.argv[1:], key=lambda p: Path(p).name)
    parts = load(paths)
    tr = parts["train"]
    shift = np.where(IS_SIGNED, 0.0, tr["x"].mean(0, dtype=np.float64))
    scale = np.sqrt(((tr["x"] - shift) ** 2).mean(0, dtype=np.float64))
    xs = {k: torch.from_numpy(((d["x"] - shift) / scale).astype(np.float32)) for k, d in parts.items()}
    ys = {k: torch.from_numpy(d["up"].astype(np.float32)) for k, d in parts.items()}
    for k, d in parts.items():
        print(f"{k:6s} {len(d):9,d} samples  up {d['up'].mean():.3f}")

    everything = TWENTY
    specs = {
        "imbalance only": lambda: Linear([0]),
        "linear, book": lambda: Linear(BOOK),
        "linear, book + flow": lambda: Linear(everything),
        "network, book": lambda: Net(BOOK),
        "network, book + flow": lambda: Net(everything),
    }
    test, yt = parts["test"], ys["test"]
    results, losses = {}, {}
    out = Path("models")
    for name, make in specs.items():
        t0 = time.time()
        seeds = [0] if name.startswith(("imb", "lin")) else [0, 1, 2]
        runs = []
        for seed in seeds:
            torch.manual_seed(seed)
            m = make()
            runs.append((fit(m, xs["train"], ys["train"], xs["valid"], ys["valid"], seed=seed), seed, m))
        runs.sort(key=lambda r: r[0])  # chosen on validation
        val, seed, model = runs[0]
        with torch.no_grad():
            s = model(xs["test"])
            loss = log_loss(s, yt).numpy().astype(np.float64)
            spread = [log_loss(m(xs["test"]), yt).mean().item() for _, _, m in runs]
        losses[name] = loss
        sn = s.numpy()
        results[name] = dict(valid=val, test=float(loss.mean()), accuracy=float(((sn > 0) == test["up"]).mean()),
                             auc=auc(sn, test["up"]), test_by_seed=spread, seconds=round(time.time() - t0, 1))
        file = name.replace(",", "").replace(" + ", "_").replace(" ", "_") + ".txt"
        export(out / file, model, scale, shift)
        r = results[name]
        print(f"{name:22s} valid {val:.5f}  test {r['test']:.5f}  accuracy {r['accuracy']:.4f}  AUC {r['auc']:.4f}"
              f"  seeds {' '.join(f'{v:.5f}' for v in spread)}  ({r['seconds']}s)")

    print("\nlog loss saved on the test part, 95% interval (5-minute blocks)")
    pairs = [("linear, book", "imbalance only"), ("linear, book + flow", "linear, book"),
             ("network, book", "linear, book"), ("network, book + flow", "network, book"),
             ("network, book + flow", "linear, book + flow")]
    comparisons = []
    for better, base in pairs:
        d = losses[base] - losses[better]
        lo, hi = block_interval(d, test["ts"])
        by_symbol = np.bincount(test["symbol"], d, 40) > 0
        present = np.bincount(test["symbol"], minlength=40) > 0
        comparisons.append(dict(model=better, against=base, saved=float(d.mean()), low=float(lo), high=float(hi),
                                symbols_better=int(by_symbol[present].sum()), symbols=int(present.sum())))
        print(f"  {better:22s} vs {base:20s} {d.mean():+.5f}  [{lo:+.5f}, {hi:+.5f}]  better in "
              f"{by_symbol[present].sum()} of {present.sum()} symbols")

    stale = []
    if len(paths) > 2:
        print(f"\nfitted on {Path(paths[0]).stem} alone, log loss on later days")
        stale = going_stale(paths)

    # a few raw test rows with every model's answer, so the C++ can be checked against them
    pick = np.random.default_rng(0).choice(len(test), 2000, replace=False)
    test["x"][pick].astype("<f4").tofile("build/parity_x.bin")
    (out / "results.json").write_text(json.dumps(dict(
        files=[Path(p).name for p in paths], samples={k: len(d) for k, d in parts.items()},
        models=results, comparisons=comparisons, fitted_on_first_day_only=stale), indent=1) + "\n")


if __name__ == "__main__":
    main()
