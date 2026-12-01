"""Cost of the estimators as the number of cells k grows.

Streams: 1000 box queries of the abrupt workload (seed 0) on the Taxi grids of
8 x 8, 16 x 16 and 32 x 32 cells (k = 64, 256, 1024) and on the one-attribute
Taxi histogram (k = 200). For our algorithms we report the time per query
(prediction and update) and the number of stored values; with --baselines, also
the time of one fit of each baseline on the 1000 queries.

Run it alone on an idle machine: the times are wall-clock times of one thread.
Rows are written to results/cost.jsonl.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import protocol as P  # noqa: E402
from online_selectivity import box_queries, datasets  # noqa: E402

T = 1000


def stored_values(name, k, learner):
    if name == "SeqMaxEnt":   # the independent constraints and the estimate
        return int(learner.diagnostics["stored_independent_constraints"]) * k + k
    if name == "ONS":         # A, its inverse and the estimate
        return 2 * k * k + k
    return k                  # FTRL: the sum of the subgradients


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baselines", action="store_true", help="also time one fit of every baseline (needs baselines/setup.sh)")
    ap.add_argument("--out", default=str(ROOT / "results" / "cost.jsonl"))
    args = ap.parse_args()

    cases = [("taxi, one attribute", datasets.static_histogram("taxi"), (200,))]
    for side in (8, 16, 32):
        w, shape, _ = datasets.static_grid("taxi", side)
        cases.append((f"taxi, {side} x {side}", w, shape))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(args.out, "w") as out:
        for label, w, shape in cases:
            k = w.size
            V, bounds = box_queries(shape, T, "abrupt", 0)
            y = V @ w
            for name in P.OURS:
                learner = P.make_online(name, k, T)
                _, seconds = P.run_online(learner, V, y)
                rows.append({"database": label, "k": k, "method": name, "ms_per_query": 1000 * seconds / T,
                             "stored_values": stored_values(name, k, learner)})
            if args.baselines:
                for name in ("NeuroCDF", "MSCN", "PtsHist"):
                    estimator = P.baseline_factory(name, len(shape))(0)
                    started = time.perf_counter()
                    estimator.fit(bounds.copy(), y.copy())
                    rows.append({"database": label, "k": k, "method": name, "fit_ms": 1000 * (time.perf_counter() - started)})
                from baselines.quicksel import run_quicksel
                r = run_quicksel(bounds, y, warmup=T - 1, max_vars=1000, policies=("frozen",))["frozen"]
                rows.append({"database": label, "k": k, "method": "QuickSel", "fit_ms": 1000 * r["fit_seconds"]})
            for r in rows[-(len(P.OURS) + (4 if args.baselines else 0)):]:
                out.write(json.dumps(r) + "\n")
            out.flush()

    print(f"{'database':20} {'k':>5}  {'method':10} {'ms per query':>13} {'stored values':>14} {'ms per fit':>11}")
    for r in rows:
        per_query = f"{r['ms_per_query']:13.3f}" if "ms_per_query" in r else " " * 13
        stored = f"{r['stored_values']:14d}" if "stored_values" in r else " " * 14
        fit = f"{r['fit_ms']:11.0f}" if "fit_ms" in r else ""
        print(f"{r['database']:20} {r['k']:5d}  {r['method']:10} {per_query} {stored} {fit}")


if __name__ == "__main__":
    main()
