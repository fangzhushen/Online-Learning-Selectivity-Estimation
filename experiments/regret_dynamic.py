"""Regret of ONS (squared loss) and FTRL (absolute loss) on the dynamic Taxi database.

Round t uses the histogram of the trips picked up on day t, with day 1 =
2019-01-01, so the database changes in every round. Regret is measured against
the best fixed histogram in hindsight (projected FISTA for the squared loss, a
linear program for the absolute loss). Runs with k = --curve-k also record the
regret every --curve-every rounds, re-solving the comparator on each prefix.
Each run is written as one JSON line; the mean final regret over the seeds is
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
from online_selectivity import FTRL, KINDS, ONS, WORKLOADS, best_fixed_abs, best_fixed_sq, generate_queries  # noqa: E402
from online_selectivity import datasets  # noqa: E402


def run(task):
    workload, kind, k, T, seed, every = task
    V = generate_queries(kind, k, T, workload, seed)
    W, _ = datasets.daily_histograms(T, k)
    sigma = np.einsum("tk,tk->t", V, W)
    ons, ftrl = ONS(k), FTRL(k, T)
    p_ons, p_ftrl = np.empty(T), np.empty(T)
    start = time.perf_counter()
    for t in range(T):
        p_ons[t] = ons.predict(V[t])
        ons.update(V[t], float(sigma[t]))
        p_ftrl[t] = ftrl.predict(V[t])
        ftrl.update(V[t], float(sigma[t]))
    seconds = time.perf_counter() - start
    sq, ab = (p_ons - sigma) ** 2, np.abs(p_ftrl - sigma)
    best_sq, best_ab = best_fixed_sq(V, sigma)[1], best_fixed_abs(V, sigma)[1]
    r = {
        "workload": workload, "kind": kind, "k": k, "T": T, "seed": seed,
        "ons_squared_loss": float(sq.sum()),
        "ftrl_absolute_loss": float(ab.sum()),
        "comparator_squared_loss": best_sq,
        "comparator_absolute_loss": best_ab,
        "squared_regret": float(sq.sum()) - best_sq,
        "absolute_regret": float(ab.sum()) - best_ab,
        "seconds": seconds,
    }
    if every:
        rounds = list(range(every, T + 1, every))
        if rounds[-1] != T:
            rounds.append(T)
        csq, cab = np.cumsum(sq), np.cumsum(ab)
        r["curve_rounds"] = rounds
        r["curve_squared_regret"] = [float(csq[t - 1] - best_fixed_sq(V[:t], sigma[:t])[1]) for t in rounds]
        r["curve_absolute_regret"] = [float(cab[t - 1] - best_fixed_abs(V[:t], sigma[:t])[1]) for t in rounds]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, nargs="+", default=[20, 50, 80, 100, 120, 150, 180, 200])
    ap.add_argument("--T", type=int, default=500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=["linear", "range"])
    ap.add_argument("--curve-k", type=int, default=200)
    ap.add_argument("--curve-every", type=int, default=10, help="0 to skip the curves")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(ROOT / "results" / "regret_dynamic.jsonl"))
    args = ap.parse_args()
    if args.T > datasets.DAYS:
        ap.error(f"the data covers {datasets.DAYS} days")

    tasks = [(wl, kind, k, args.T, s, args.curve_every if k == args.curve_k else 0)
             for wl in args.workloads for kind in args.kinds for k in args.k for s in args.seeds]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool, open(args.out, "w") as f:
        for r in pool.map(run, tasks):
            f.write(json.dumps(r) + "\n")
            rows.append(r)
    print(f"{len(rows)} runs written to {args.out}\n")

    print(f"Regret on the dynamic Taxi database, T = {args.T}, mean over {len(args.seeds)} seeds")
    print(f"{'workload':12} {'queries':8} {'algorithm':15}" + "".join(f"{'k=' + str(k):>9}" for k in args.k))
    for wl in args.workloads:
        for kind in args.kinds:
            for name, key in (("ONS, squared", "squared_regret"), ("FTRL, absolute", "absolute_regret")):
                vals = [np.mean([r[key] for r in rows if (r["workload"], r["kind"], r["k"]) == (wl, kind, k)])
                        for k in args.k]
                print(f"{wl:12} {kind:8} {name:15}" + "".join(f"{v:9.4f}" for v in vals))


if __name__ == "__main__":
    main()
