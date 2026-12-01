"""Streams, update policies and metrics of the comparison with the baselines.

A stream is a sequence of box queries with their true selectivities. Our
algorithms predict a round and are then updated with its selectivity. A
baseline is fitted on the queries and selectivities of the first WARMUP rounds
and then follows one of two policies:

    frozen    never refitted
    periodic  refitted from scratch every PERIOD rounds on all revealed rounds

Every policy predicts a round before its selectivity is revealed. Rounds
WARMUP + 1, ..., T are scored.
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from online_selectivity import FTRL, ONS, SeqMaxEnt, box_queries  # noqa: E402
from online_selectivity import datasets  # noqa: E402

WARMUP, PERIOD = 40, 20
OURS = ("SeqMaxEnt", "ONS", "FTRL")
BASELINES = ("NeuroCDF", "MSCN", "PtsHist", "QuickSel")
POLICIES = ("frozen", "periodic")


# ---------------------------------------------------------------- streams
def build_stream(setting, dataset, workload, seed, T):
    """Queries V (T, k), box bounds (T, 2 d), selectivities y and the number of
    records of the database in each round (used by the q-error).

    setting: static or static2d (one histogram), dynamic or dynamic2d (daily Taxi)."""
    if setting == "static":
        w = datasets.static_histogram(dataset)
        shape, records = (w.size,), np.full(T, float(datasets.record_count(dataset)))
    elif setting == "static2d":
        w, shape, n = datasets.static_grid(dataset)
        records = np.full(T, float(n))
    elif setting == "dynamic":
        w, records = datasets.daily_histograms(T)
        shape = (w.shape[1],)
    elif setting == "dynamic2d":
        w, records = datasets.daily_grid_histograms(T)
        shape = (32, 32)
    else:
        raise ValueError(f"unknown setting {setting!r}")
    V, bounds = box_queries(shape, T, workload, seed)
    y = V @ w if w.ndim == 1 else np.einsum("tk,tk->t", V, w)
    return {"V": V, "bounds": bounds, "y": y, "records": records, "dims": len(shape)}


# ---------------------------------------------------------------- our algorithms
def make_online(name, k, T):
    if name == "SeqMaxEnt":
        return SeqMaxEnt(k)
    if name == "ONS":
        return ONS(k)
    if name == "FTRL":
        return FTRL(k, T)
    raise ValueError(f"unknown algorithm {name!r}")


def run_online(learner, V, y):
    """Predictions of all rounds, clipped to [0, 1], and the wall-clock seconds."""
    T = len(y)
    preds = np.empty(T)
    started = time.perf_counter()
    for t in range(T):
        preds[t] = learner.predict(V[t])
        learner.update(V[t], float(y[t]))
    return np.clip(preds, 0.0, 1.0), time.perf_counter() - started


# ---------------------------------------------------------------- baselines
def baseline_factory(name, dims):
    """factory(seed) returns a fresh estimator with fit(bounds, y) and predict(bounds)."""
    from baselines.neural import NeuralBaseline
    from baselines.ptshist import PtsHistBaseline
    if name == "PtsHist":
        return lambda seed: PtsHistBaseline(dims, seed=seed)
    return lambda seed: NeuralBaseline(name, dims, seed=seed)


def run_batch(factory, bounds, y, seed, policies=POLICIES):
    """Predictions of every policy (NaN on the warm-up rounds) and the timings."""
    bounds = np.asarray(bounds, dtype=float)
    y = np.asarray(y, dtype=float)
    T = len(y)
    stats = {"fit_seconds": {p: 0.0 for p in policies}, "n_fits": {p: 0 for p in policies},
             "predict_seconds": {p: 0.0 for p in policies}}

    def fit(prefix):
        est = factory(int(seed + 1009 * prefix))
        t0 = time.perf_counter()
        est.fit(bounds[:prefix].copy(), y[:prefix].copy())
        return est, time.perf_counter() - t0

    initial, seconds = fit(WARMUP)
    models = {p: initial for p in policies}
    for p in policies:
        stats["fit_seconds"][p] += seconds
        stats["n_fits"][p] += 1
    out = {p: np.full(T, np.nan) for p in policies}
    for t in range(WARMUP, T):
        for p in policies:
            t0 = time.perf_counter()
            value = float(np.asarray(models[p].predict(bounds[t:t + 1]), dtype=float)[0])
            stats["predict_seconds"][p] += time.perf_counter() - t0
            out[p][t] = value if np.isfinite(value) else 0.0
        revealed = t + 1
        if "periodic" in policies and revealed < T and (revealed - WARMUP) % PERIOD == 0:
            models["periodic"], seconds = fit(revealed)
            stats["fit_seconds"]["periodic"] += seconds
            stats["n_fits"]["periodic"] += 1
    return out, stats


# ---------------------------------------------------------------- metrics
def q_errors(pred, y, records):
    """max(a / b, b / a) with a = max(n * pred, 1) and b = max(n * y, 1), n the
    number of records: a selectivity below one tuple counts as one tuple."""
    n = np.broadcast_to(np.asarray(records, dtype=float), np.shape(y))
    a = np.maximum(n * np.clip(pred, 0.0, 1.0), 1.0)
    b = np.maximum(n * np.asarray(y, dtype=float), 1.0)
    return np.maximum(a / b, b / a)


def score(pred, y, records):
    """Metrics over the scored rounds WARMUP + 1, ..., T."""
    p = np.clip(np.asarray(pred, dtype=float)[WARMUP:], 0.0, 1.0)
    y = np.asarray(y, dtype=float)[WARMUP:]
    n = np.broadcast_to(np.asarray(records, dtype=float), np.shape(pred))[WARMUP:]
    err = p - y
    q = q_errors(p, y, n)
    return {"squared_loss": float(np.sum(err ** 2)), "absolute_loss": float(np.sum(np.abs(err))),
            "q50": float(np.percentile(q, 50)), "q90": float(np.percentile(q, 90)),
            "q99": float(np.percentile(q, 99)), "exact": float(np.mean(np.abs(err) < 1e-6))}
