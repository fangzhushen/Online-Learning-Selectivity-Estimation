"""Our algorithms in the settings of the comparison with other estimators.

    python experiments/compare.py static      # Taxi, Power, Forest; one attribute (k = 200), T = 500
    python experiments/compare.py dynamic     # daily Taxi; one attribute, T = 500 days
    python experiments/compare.py static2d    # the three databases on 32 x 32 cells, T = 1000
    python experiments/compare.py dynamic2d   # daily Taxi on 32 x 32 cells, T = 500 days

Every stream (database, workload, seed) is run with SeqMaxEnt (static databases
only), ONS and FTRL. One file per stream and algorithm is written to
results/compare/<setting>/, holding the predictions of all rounds; existing
files are skipped, so an interrupted run can be resumed. experiments/report.py
turns the files into the tables.

Each process uses one thread (the script sets this unless the variables are
already defined). Use at most as many processes as the machine has cores: the
runs on two attributes become much slower otherwise.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import protocol as P  # noqa: E402
from online_selectivity import WORKLOADS  # noqa: E402

RESULTS = ROOT / "results" / "compare"
# number of rounds and databases of each setting
SETTINGS = {
    "static": {"T": 500, "datasets": ("taxi", "power", "forest")},
    "static2d": {"T": 1000, "datasets": ("taxi", "power", "forest")},
    "dynamic": {"T": 500, "datasets": ("taxi",)},
    "dynamic2d": {"T": 500, "datasets": ("taxi",)},
}


def result_path(spec, method):
    return RESULTS / spec["setting"] / f"{spec['dataset']}_{spec['workload']}_T{spec['T']}_s{spec['seed']}__{method}.npz"


def run_task(task):
    spec, method = task
    path = result_path(spec, method)
    started = time.perf_counter()
    try:
        s = P.build_stream(spec["setting"], spec["dataset"], spec["workload"], spec["seed"], spec["T"])
        learner = P.make_online(method, s["V"].shape[1], spec["T"])
        preds, seconds = P.run_online(learner, s["V"], s["y"])
        info = {"seconds": seconds}
        if method == "SeqMaxEnt":
            d = learner.diagnostics
            info.update(max_residual=d["max_solver_residual"], solver_failures=d["solver_failures"],
                        stored_constraints=d["stored_independent_constraints"])
        scores = P.score(preds, s["y"], s["records"])
        meta = {"spec": spec, "method": method, "info": info, "scores": scores}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, predictions=preds, labels=s["y"], records=s["records"],
                            meta=json.dumps(meta, default=float))
        os.replace(tmp, path)
        return path.name, time.perf_counter() - started, round(scores["squared_loss"], 4)
    except Exception as error:  # reported at the end, the other tasks go on
        return path.name, None, f"{type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("setting", choices=list(SETTINGS))
    ap.add_argument("--algorithms", nargs="+", choices=P.ALGORITHMS)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--T", type=int, help="number of rounds (default: the value of the paper)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    setting = SETTINGS[args.setting]
    dynamic = args.setting.startswith("dynamic")
    methods = args.algorithms or [m for m in P.ALGORITHMS if not (m == "SeqMaxEnt" and dynamic)]
    if "SeqMaxEnt" in methods and dynamic:
        ap.error("SeqMaxEnt is defined for static databases")

    tasks = []
    for dataset in args.datasets or setting["datasets"]:
        for workload in args.workloads:
            for seed in args.seeds:
                spec = {"setting": args.setting, "dataset": dataset, "workload": workload, "seed": seed,
                        "T": args.T or setting["T"]}
                tasks += [(spec, m) for m in methods if args.overwrite or not result_path(spec, m).exists()]
    print(f"{args.setting}: {len(tasks)} tasks, {args.workers} processes", flush=True)
    started, failed = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_task, t) for t in tasks]
        for i, f in enumerate(as_completed(futures), 1):
            name, seconds, detail = f.result()
            if seconds is None:
                failed.append((name, detail))
                print(f"{i}/{len(tasks)} {name} FAILED", flush=True)
            else:
                print(f"{i}/{len(tasks)} {name} {seconds:.1f}s squared loss {detail}", flush=True)
    print(f"done in {time.perf_counter() - started:.0f}s, {len(failed)} failed")
    for name, detail in failed:
        print(f"\n{name}\n{detail}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
