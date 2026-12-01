"""Cost of our algorithms as the number of cells k grows.

Streams: 1000 box queries of the abrupt workload (seed 0) on the Taxi grids of
8 x 8, 16 x 16 and 32 x 32 cells (k = 64, 256, 1024) and on the one-attribute
Taxi histogram (k = 200). We report the time per query (prediction and update)
and the number of stored values.

Run it alone on an idle machine: the times are wall-clock times of one thread.
Rows are written to results/cost.jsonl.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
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
    ap.add_argument("--out", default=str(ROOT / "results" / "cost.jsonl"))
    args = ap.parse_args()

    cases = [("taxi, one attribute", datasets.static_histogram("taxi"), (200,))]
    for side in (8, 16, 32):
        w, shape, _ = datasets.static_grid("taxi", side)
        cases.append((f"taxi, {side} x {side}", w, shape))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"{'database':20} {'k':>5}  {'algorithm':10} {'ms per query':>13} {'stored values':>14}")
    with open(args.out, "w") as out:
        for label, w, shape in cases:
            k = w.size
            V, _ = box_queries(shape, T, "abrupt", 0)
            y = V @ w
            for name in P.ALGORITHMS:
                learner = P.make_online(name, k, T)
                _, seconds = P.run_online(learner, V, y)
                r = {"database": label, "k": k, "algorithm": name, "ms_per_query": 1000 * seconds / T,
                     "stored_values": stored_values(name, k, learner)}
                out.write(json.dumps(r) + "\n")
                out.flush()
                print(f"{label:20} {k:5d}  {name:10} {r['ms_per_query']:13.3f} {r['stored_values']:14d}", flush=True)


if __name__ == "__main__":
    main()
