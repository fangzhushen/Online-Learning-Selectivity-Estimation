"""Tables of the comparison, from the files written by compare.py.

    python experiments/report.py              # all settings that have results
    python experiments/report.py static       # one setting

For every database and workload, one line per algorithm: cumulative squared
loss, cumulative absolute loss and 90th-percentile q-error over the scored
rounds (41, ..., T), and the wall-clock time of a stream (the predictions and
updates of all rounds), all averaged over the streams (seeds).
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import protocol as P  # noqa: E402

RESULTS = ROOT / "results" / "compare"
SETTINGS = ("static", "dynamic", "static2d", "dynamic2d")
TITLES = {"static": "static databases, one attribute", "dynamic": "dynamic database, one attribute",
          "static2d": "static databases, two attributes", "dynamic2d": "dynamic database, two attributes"}


def load(setting):
    """{(dataset, workload, T): {algorithm: [one dict per stream]}}"""
    cells = defaultdict(lambda: defaultdict(list))
    for path in sorted((RESULTS / setting).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        spec = meta["spec"]
        cells[(spec["dataset"], spec["workload"], spec["T"])][meta["method"]].append(
            {**meta["scores"], "seconds": meta["info"]["seconds"]})
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("settings", nargs="*", help="out of " + ", ".join(SETTINGS) + " (default: all)")
    args = ap.parse_args()
    unknown = [s for s in args.settings if s not in SETTINGS]
    if unknown:
        ap.error(f"unknown settings: {', '.join(unknown)}")

    shown = False
    for setting in args.settings or SETTINGS:
        cells = load(setting)
        if not cells:
            continue
        shown = True
        print(f"\n{setting}: {TITLES[setting]}")
        print(f"{'database':9} {'workload':12} {'T':>5}  {'algorithm':10} {'sq. loss':>9} {'abs. loss':>9} {'q-err 90':>9} "
              f"{'seconds':>8} {'streams':>7}")
        for (dataset, workload, T), series in sorted(cells.items()):
            for name in sorted(series, key=P.ALGORITHMS.index):
                runs = series[name]
                mean = lambda key: float(np.mean([r[key] for r in runs]))
                print(f"{dataset:9} {workload:12} {T:5d}  {name:10} {mean('squared_loss'):9.4f} {mean('absolute_loss'):9.3f} "
                      f"{mean('q90'):9.3f} {mean('seconds'):8.2f} {len(runs):7d}")
            print()
    if not shown:
        print(f"no results in {RESULTS}; run experiments/compare.py first")


if __name__ == "__main__":
    main()
