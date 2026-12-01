"""Plots of the regret experiments, from the files in results/.

    python experiments/plot.py                 # linear queries
    python experiments/plot.py --kind range    # range queries
    python experiments/plot.py --dataset power # static panels on another database

Writes results/figures/regret_<kind>.pdf (regret on the static and the dynamic
Taxi database, against the support size k and along the query stream) and
results/figures/adversarial.pdf (regret on the adversarial workloads with the
lower and upper bounds). A panel whose result file is missing is left empty.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
STYLE = {"abrupt": dict(color="tab:blue", marker="o"), "oscillating": dict(color="tab:orange", marker="s")}


def read(name):
    path = RESULTS / name
    return [json.loads(line) for line in path.open()] if path.exists() else []


def mean_by(rows, key, value):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r[value])
    xs = sorted(groups)
    return np.array(xs), np.array([np.mean(groups[x], axis=0) for x in xs])


def regret_figure(kind, dataset):
    static = [r for r in read("regret_static.jsonl") if r["kind"] == kind and r["dataset"] == dataset]
    dynamic = [r for r in read("regret_dynamic.jsonl") if r["kind"] == kind]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.2))
    for row, (rows, algorithms, title) in enumerate((
            (static, ("SeqMaxEnt", "SeqMaxEnt"), f"static {dataset}"),
            (dynamic, ("ONS", "FTRL"), "dynamic taxi"))):
        for col, loss in enumerate(("squared", "absolute")):
            vary_k, stream = axes[row, col], axes[row, col + 2]
            for workload, style in STYLE.items():
                runs = [r for r in rows if r["workload"] == workload]
                if not runs:
                    continue
                ks, regret = mean_by(runs, "k", f"{loss}_regret")
                vary_k.plot(ks, regret, label=workload, markersize=3, **style)
                kmax = int(ks.max())
                curves = [r for r in runs if r["k"] == kmax]
                if row == 0:       # the static runs store the regret after every round
                    y = np.mean([r[f"curve_{loss}"] for r in curves], axis=0)
                    stream.plot(np.arange(1, len(y) + 1), y, label=workload, color=style["color"])
                elif all("curve_rounds" in r for r in curves):
                    y = np.mean([r[f"curve_{loss}_regret"] for r in curves], axis=0)
                    stream.plot(curves[0]["curve_rounds"], y, label=workload, markersize=2, **style)
                stream.set_title(f"{title}, {algorithms[col]}, k = {kmax}", fontsize=9)
            vary_k.set_title(f"{title}, {algorithms[col]}", fontsize=9)
            vary_k.set_xlabel("support size k")
            stream.set_xlabel("round t")
            for ax in (vary_k, stream):
                ax.set_ylabel(f"regret ({loss} loss)")
                if ax.lines:
                    ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{kind} queries", fontsize=10)
    fig.tight_layout()
    return fig


def adversarial_figure():
    panels = [("A", "k", "SeqMaxEnt", "static, squared loss, range queries", False),
              ("B", "k", "SeqMaxEnt", "static, absolute loss, subset queries", True),
              ("C", "T", "ONS", "dynamic, squared loss, point query", True),
              ("D", "T", "FTRL (l2)", "dynamic, absolute loss, point query", True)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9))
    for ax, (instance, size, algorithm, title, log_y) in zip(axes, panels):
        rows = [r for r in read(f"adversarial_{instance}.jsonl") if r["algorithm"] == algorithm]
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("support size k" if size == "k" else "number of rounds T")
        ax.set_ylabel("regret")
        if not rows:
            continue
        x, regret = mean_by(rows, size, "regret")
        ax.plot(x, regret, color="tab:blue", marker="o", markersize=3, label=algorithm.split(" (")[0])
        ax.plot(x, mean_by(rows, size, "upper_bound")[1], color="black", linestyle=":", label="upper bound")
        ax.plot(x, mean_by(rows, size, "lower_bound")[1], color="black", linestyle="--", label="lower bound")
        ax.set_xscale("log", base=2 if size == "k" else 10)
        if log_y:
            ax.set_yscale("log")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=("linear", "range"), default="linear")
    ap.add_argument("--dataset", choices=("taxi", "power", "forest"), default="taxi")
    args = ap.parse_args()
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    regret_figure(args.kind, args.dataset).savefig(out / f"regret_{args.kind}.pdf")
    adversarial_figure().savefig(out / "adversarial.pdf")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
