"""Tables of the comparison, from the files written by compare.py.

    python experiments/report.py              # all settings that have results
    python experiments/report.py static       # one setting
    python experiments/report.py --frozen     # also the baselines without refits

For every database and workload, one line per method: cumulative squared loss,
cumulative absolute loss and 90th-percentile q-error over the scored rounds
(41, ..., T), and the wall-clock time of a stream, all averaged over the
streams (seeds). The time of our algorithms covers the predictions and updates
of all rounds; the time of a baseline covers its fits and its predictions.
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
    """{(dataset, workload, T): {series: [one dict per stream]}}; a series is one of our
    algorithms or a baseline under one policy."""
    cells = defaultdict(lambda: defaultdict(list))
    for path in sorted((RESULTS / setting).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        spec, method, info = meta["spec"], meta["method"], meta["info"]
        for policy, scores in meta["scores"].items():
            if policy == "online":
                name, seconds = method, info["seconds"]
            else:
                name = f"{method} ({policy})"
                seconds = info["fit_seconds"][policy] + info["predict_seconds"][policy]
            cells[(spec["dataset"], spec["workload"], spec["T"])][name].append({**scores, "seconds": seconds})
    return cells


def order(name):
    method = name.split(" (")[0]
    return ((P.OURS + P.BASELINES).index(method), name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("settings", nargs="*", help="out of " + ", ".join(SETTINGS) + " (default: all)")
    ap.add_argument("--frozen", action="store_true", help="also show the baselines that are never refitted")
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
        print(f"{'database':9} {'workload':12} {'T':>5}  {'method':20} {'sq. loss':>9} {'abs. loss':>9} {'q-err 90':>9} "
              f"{'seconds':>8} {'streams':>7}")
        for (dataset, workload, T), series in sorted(cells.items()):
            for name in sorted(series, key=order):
                if name.endswith("(frozen)") and not args.frozen:
                    continue
                runs = series[name]
                mean = lambda key: float(np.mean([r[key] for r in runs]))
                label = name.replace(" (periodic)", "")
                q90 = mean("q90")
                q90 = f"{q90:9.3f}" if q90 < 1e4 else f"{q90:9.2e}"
                print(f"{dataset:9} {workload:12} {T:5d}  {label:20} {mean('squared_loss'):9.4f} {mean('absolute_loss'):9.3f} "
                      f"{q90} {mean('seconds'):8.2f} {len(runs):7d}")
            print()
    if not shown:
        print(f"no results in {RESULTS}; run experiments/compare.py first")


if __name__ == "__main__":
    main()
