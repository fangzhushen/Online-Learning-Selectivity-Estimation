"""Regret of SeqMaxEnt on the static databases.

One run per database, workload, query class, support size k and seed. The
learner starts from the uniform histogram and predicts the selectivity of every
query before it is revealed. The true histogram has zero loss on a static
database, so the cumulative loss is the regret. Each run is written as one JSON
line, including the regret after every round; the mean over the seeds is
printed at the end.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # we parallelize over runs

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from online_selectivity import KINDS, WORKLOADS, SeqMaxEnt, generate_queries  # noqa: E402
from online_selectivity import datasets  # noqa: E402


def run(task):
    dataset, workload, kind, k, T, seed = task
    V = generate_queries(kind, k, T, workload, seed)
    w = datasets.static_histogram(dataset, k)
    sigma = V @ w
    learner = SeqMaxEnt(k)
    err = np.empty(T)
    start = time.perf_counter()
    for t in range(T):
        err[t] = sigma[t] - learner.predict(V[t])
        learner.update(V[t], sigma[t])
    seconds = time.perf_counter() - start
    sq, ab = np.cumsum(err * err), np.cumsum(np.abs(err))
    return {
        "dataset": dataset, "workload": workload, "kind": kind, "k": k, "T": T, "seed": seed,
        "squared_regret": float(sq[-1]),
        "absolute_regret": float(ab[-1]),
        "curve_squared": sq.tolist(),
        "curve_absolute": ab.tolist(),
        "max_residual": learner.max_residual,
        "seconds": seconds,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=datasets.NAMES, default=["taxi"])
    ap.add_argument("--k", type=int, nargs="+", default=[20, 50, 80, 100, 120, 150, 180, 200])
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=["linear", "range"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(ROOT / "results" / "regret_static.jsonl"))
    args = ap.parse_args()

    tasks = [(d, wl, kind, k, args.T, s) for d in args.datasets for wl in args.workloads
             for kind in args.kinds for k in args.k for s in args.seeds]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool, open(args.out, "w") as f:
        for r in pool.map(run, tasks):
            f.write(json.dumps(r) + "\n")
            rows.append(r)
    print(f"{len(rows)} runs written to {args.out}")
    print(f"largest deviation from an observed selectivity: {max(r['max_residual'] for r in rows):.1e}\n")

    print(f"Regret of SeqMaxEnt on static databases, T = {args.T}, mean over {len(args.seeds)} seeds")
    print(f"{'database':9} {'workload':12} {'queries':8} {'loss':9}" + "".join(f"{'k=' + str(k):>9}" for k in args.k))
    for d in args.datasets:
        for wl in args.workloads:
            for kind in args.kinds:
                for loss in ("squared", "absolute"):
                    vals = [np.mean([r[f"{loss}_regret"] for r in rows
                                     if (r["dataset"], r["workload"], r["kind"], r["k"]) == (d, wl, kind, k)])
                            for k in args.k]
                    print(f"{d:9} {wl:12} {kind:8} {loss:9}" + "".join(f"{v:9.4f}" for v in vals))


if __name__ == "__main__":
    main()
