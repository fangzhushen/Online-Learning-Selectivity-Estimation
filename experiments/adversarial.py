"""Adversarial workloads: the randomized instances of our lower-bound proofs.

  A  static database, squared loss, range queries. All tuples lie in one random
     bin, which the queries locate by binary search. Every algorithm has
     expected regret at least floor(log2 k) / 4.
  B  static database, absolute loss, subset queries. The Hadamard instance with
     delta = 1 / (4 sqrt(d ln d)), d the largest power of two that is at most k.
     Every algorithm has expected regret at least (d - 1) delta / 4.
  C  dynamic database, squared loss, one point query on k = 2 bins. The
     selectivity of each round is a coin flip with a bias drawn uniformly from
     [0, 1]. Every algorithm has expected regret Omega(log T).
  D  dynamic database, absolute loss, the same query. The selectivity is a fair
     coin flip, and every algorithm has expected regret Omega(sqrt(T)).

We run SeqMaxEnt on A and B, ONS on C and FTRL on D (with the squared l2
regularizer, which is the one for point queries, and with the negative-entropy
regularizer). Regret is measured against the best fixed histogram in hindsight,
which has zero loss in A and B. The rows are written to
results/adversarial_<instance>.jsonl and the mean regret is printed next to the
lower and upper bounds.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # we parallelize over instances

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from online_selectivity import FTRL, ONS, SeqMaxEnt  # noqa: E402


def rng_for(instance, *key):
    return np.random.default_rng(np.random.SeedSequence([ord(instance), *[int(x) for x in key]]))


def predictions(learner, V, y):
    p = np.empty(len(y))
    for t in range(len(y)):
        p[t] = learner.predict(V[t])
        learner.update(V[t], float(y[t]))
    return np.clip(p, 0.0, 1.0)


# ---------------------------------------------------------------- instances
def instance_A(k, seed, extra=200):
    rng = rng_for("A", k, seed)
    target = int(rng.integers(k))
    lo, hi, rows = 0, k, []
    while hi - lo > 1:
        mid = (lo + hi) // 2
        v = np.zeros(k)
        v[lo:mid] = 1.0
        rows.append(v)
        lo, hi = (lo, mid) if target < mid else (mid, hi)
    for _ in range(extra):  # arbitrary range queries after the bin has been located
        a, b = sorted(rng.integers(0, k + 1, size=2))
        v = np.zeros(k)
        v[a:max(b, a + 1)] = 1.0
        rows.append(v)
    w = np.zeros(k)
    w[target] = 1.0
    V = np.vstack(rows)
    return V, V @ w


def sylvester(d):
    H = np.ones((1, 1))
    while H.shape[0] < d:
        H = np.block([[H, H], [H, -H]])
    return H


def instance_B(k, seed):
    rng = rng_for("B", k, seed)
    d = 2 ** int(np.floor(np.log2(k)))
    H = sylvester(d)
    delta = 1.0 / (4.0 * np.sqrt(d * np.log(d)))
    while True:  # redraw the signs until the histogram is non-negative
        Y = np.concatenate([[1.0], delta * rng.choice([-1.0, 1.0], size=d - 1)])
        w_head = H.T @ Y / d
        if w_head.min() >= 0.0:
            break
    w = np.zeros(k)
    w[:d] = w_head / w_head.sum()
    V = np.zeros((d, k))
    V[0] = 1.0
    V[1:, :d] = 0.5 * (1.0 + H[1:])
    return V, np.clip(V @ w, 0.0, 1.0), (d - 1) * delta / 4.0


def coin_flips(instance, T, seed):
    """The point query (1, 0) in every round; its selectivity is a coin flip."""
    rng = rng_for(instance, seed)
    bias = rng.random() if instance == "C" else 0.5
    V = np.tile(np.array([1.0, 0.0]), (T, 1))
    return V, (rng.random(T) < bias).astype(float)


# ---------------------------------------------------------------- runs
def run(task):
    instance, param, seed = task
    rows = []
    if instance == "A":
        V, y = instance_A(param, seed)
        err = predictions(SeqMaxEnt(param), V, y) - y
        rows.append({"k": param, "algorithm": "SeqMaxEnt", "regret": float(np.sum(err ** 2)),
                     "lower_bound": 0.25 * np.floor(np.log2(param)), "upper_bound": 0.5 * np.log(param)})
    elif instance == "B":
        V, y, lower = instance_B(param, seed)
        err = predictions(SeqMaxEnt(param), V, y) - y
        rows.append({"k": param, "algorithm": "SeqMaxEnt", "regret": float(np.sum(np.abs(err))),
                     "lower_bound": lower, "upper_bound": float(np.sqrt((param - 1) * 0.5 * np.log(param)))})
    elif instance == "C":  # one stream, regret at every checkpoint
        V, y = coin_flips("C", max(param), seed)
        loss = np.cumsum((predictions(ONS(2), V, y) - y) ** 2)
        ones = np.cumsum(y)
        for T in param:
            comparator = float(np.sum((y[:T] - ones[T - 1] / T) ** 2))
            rows.append({"T": T, "algorithm": "ONS", "regret": float(loss[T - 1]) - comparator,
                         "lower_bound": float(np.sum(1.0 / (6.0 * (np.arange(1, T + 1) + 1)))),
                         "upper_bound": 24.0 * np.log(T)})  # 2 (1 / alpha + G D) k ln T with k = 2
    elif instance == "D":  # the learning rate of FTRL depends on T: one stream per horizon
        for T in param:
            V, y = coin_flips("D", T, seed)
            comparator = float(min(y.sum(), T - y.sum()))
            for name, regularizer in (("FTRL (l2)", "l2"), ("FTRL (entropy)", "entropy")):
                loss = float(np.sum(np.abs(predictions(FTRL(2, T, regularizer), V, y) - y)))
                rows.append({"T": T, "algorithm": name, "regret": loss - comparator,
                             "lower_bound": float(np.sqrt(T / (2 * np.pi))),  # E |Bin(T, 1/2) - T/2|
                             "upper_bound": float(np.sqrt(2.0 * T))})
    return [{"instance": instance, "seed": seed, **r} for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    ap.add_argument("--quick", action="store_true", help="fewer and smaller instances")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    q = args.quick
    tasks = []
    if "A" in args.instances:
        tasks += [("A", 2 ** e, s) for e in range(3, 10 if q else 13) for s in range(5 if q else 30)]
    if "B" in args.instances:
        tasks += [("B", 2 ** e, s) for e in range(4, 8 if q else 11) for s in range(3 if q else 10)]
    if "C" in args.instances:
        checkpoints = [100, 300, 1000, 3000, 10000] + ([] if q else [30000, 100000])
        tasks += [("C", checkpoints, s) for s in range(10 if q else 100)]
    if "D" in args.instances:
        horizons = [100, 300, 1000, 3000] + ([] if q else [10000, 30000])
        tasks += [("D", horizons, s) for s in range(10 if q else 100)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, tasks):
            rows += result
    for instance in args.instances:
        with open(out / f"adversarial_{instance}.jsonl", "w") as f:
            for r in rows:
                if r["instance"] == instance:
                    f.write(json.dumps(r) + "\n")

    titles = {"A": "static database, squared loss, range queries",
              "B": "static database, absolute loss, subset queries",
              "C": "dynamic database, squared loss, point query",
              "D": "dynamic database, absolute loss, point query"}
    for instance in args.instances:
        size = "k" if instance in "AB" else "T"
        groups = defaultdict(list)
        for r in rows:
            if r["instance"] == instance:
                groups[(r["algorithm"], r[size])].append(r)
        print(f"\nInstance {instance}: {titles[instance]}")
        print(f"{'algorithm':15} {size:>7} {'instances':>10} {'lower bound':>12} {'regret':>10} {'upper bound':>12}")
        for (name, n), g in sorted(groups.items()):
            mean = lambda key: float(np.mean([r[key] for r in g]))
            print(f"{name:15} {n:7d} {len(g):10d} {mean('lower_bound'):12.3f} {mean('regret'):10.3f} {mean('upper_bound'):12.3f}")


if __name__ == "__main__":
    main()
