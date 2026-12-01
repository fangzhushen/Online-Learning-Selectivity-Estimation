"""The databases of the experiments, loaded from data/ (see data/README.md).

One attribute. data/<name>/counts.npy holds the number of tuples in each of 200
bins of fixed width. The database of support size k consists of the tuples in
the first k bins, so a larger k extends the domain instead of refining the bins.

Two attributes. data/<name>/grid_32x32.npy is the joint histogram of a pair of
attributes on a grid of 32 x 32 cells, numbered row by row (k = 1024).

Dynamic databases (Taxi only). Row t - 1 of daily_counts.npy and of
daily_grid_32x32.npy holds the counts of the trips picked up on day t, where
day 1 is 2019-01-01. The database of round t is the histogram of that day.
"""

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NAMES = ("taxi", "power", "forest")
DAYS = 731


def static_histogram(name, k=200):
    """Normalized histogram of the tuples in the first k bins."""
    counts = np.load(DATA_DIR / name / "counts.npy")[:k].astype(float)
    return counts / counts.sum()


def record_count(name, k=200):
    """Number of tuples in the first k bins."""
    return int(np.load(DATA_DIR / name / "counts.npy")[:k].sum())


def daily_histograms(T, k=200):
    """Dynamic Taxi database on one attribute: (W, n), where row t - 1 of W is the
    histogram of day t over the first k bins and n holds the trips per day."""
    counts = np.load(DATA_DIR / "taxi" / "daily_counts.npy")[:T, :k].astype(float)
    totals = counts.sum(axis=1)
    return counts / totals[:, None], totals


def static_grid(name, side=32):
    """Two-attribute database: (w, shape, records) with w the flattened histogram."""
    hist = np.load(DATA_DIR / name / f"grid_{side}x{side}.npy").astype(float)
    records = int(json.loads((DATA_DIR / name / "meta.json").read_text())["grid"]["records"])
    return (hist / hist.sum()).reshape(-1), hist.shape, records


def daily_grid_histograms(T):
    """Dynamic Taxi database on two attributes: (W, n) as in daily_histograms,
    over the 32 x 32 cells of (trip_distance, fare_amount)."""
    counts = np.load(DATA_DIR / "taxi" / "daily_grid_32x32.npy")[:T].astype(float)
    totals = counts.sum(axis=1)
    return counts / totals[:, None], totals
