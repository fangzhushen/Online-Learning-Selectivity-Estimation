"""Query workloads.

At round t the query is drawn from a window with centre c_t and width B_t on the
domain rescaled to [0, 1]. The workload decides how the window moves:

  abrupt       the T rounds form 5 phases of equal length; c_t is fixed within a
               phase and jumps to a new random centre, at least 0.25 away, at
               each phase change. B_t = 0.5.
  oscillating  c_t = 0.5 - 0.4 cos(2 pi (t - 1) / 80), B_t ~ U[0.3, 0.5].

Given the window, a range query is the indicator of the bins covered by an
interval of length h_t ~ U[0.1, 0.3] placed at a random position inside the
window (clipped to [0, 1] and rounded outward to bin boundaries). A linear
query has v_ti ~ U[0, 1] for every bin i whose centre lies in the window and
v_ti = 0 otherwise. On a grid over two attributes, a query is a box: the
product of two such intervals, one per attribute, drawn independently.

Each kind of random draw has its own seed sequence, so the window of a seed
does not depend on k or on the query class.
"""

import numpy as np

WORKLOADS = ("abrupt", "oscillating")
KINDS = ("range", "linear")

PHASES = 5
MIN_JUMP = 0.25
PERIOD = 80
SECOND_AXIS = 7919  # seed offset of the second attribute of a box


def _rng(seed, stream, *extra):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, *extra]))


def abrupt_centers(seed):
    """Centres of the phases of the abrupt workload.

    Redrawn until the windows reach both ends of the domain, so that every bin
    is queried at some point."""
    rng = _rng(seed, 17)
    while True:
        c = np.empty(PHASES)
        c[0] = rng.random()
        for i in range(1, PHASES):
            x = rng.random()
            while abs(x - c[i - 1]) < MIN_JUMP:
                x = rng.random()
            c[i] = x
        if c.min() <= 0.25 and c.max() >= 0.75:
            return c


def window(T, workload, seed):
    """Centres and widths of the query window in rounds 1..T."""
    if workload == "abrupt":
        phase = np.minimum(np.arange(T) * PHASES // T, PHASES - 1)
        return abrupt_centers(seed)[phase], np.full(T, 0.5)
    if workload == "oscillating":
        centers = 0.5 - 0.4 * np.cos(2 * np.pi * np.arange(T) / PERIOD)
        return centers, _rng(seed, 509).uniform(0.3, 0.5, size=T)
    raise ValueError(f"unknown workload {workload!r}")


def range_intervals(T, workload, seed):
    """End points on [0, 1] of the range queries, before rounding to bins."""
    centers, widths = window(T, workload, seed)
    h = 0.1 + 0.2 * _rng(seed, 211).random(T)
    # the midpoint is within 0.1 of the window centre and the interval stays in the window
    r = np.minimum(0.1, (widths - h) / 2)
    mid = np.clip(centers - r + 2 * r * _rng(seed, 212).random(T), 0, 1)
    return np.clip(mid - h / 2, 0, 1), np.clip(mid + h / 2, 0, 1)


def _covered_bins(left, right, k):
    start = np.clip(np.floor(k * left).astype(int), 0, k - 1)
    stop = np.maximum(np.clip(np.ceil(k * right).astype(int), 1, k), start + 1)
    return start, stop


def range_queries(k, T, workload, seed):
    start, stop = _covered_bins(*range_intervals(T, workload, seed), k)
    bins = np.arange(k)
    return ((bins >= start[:, None]) & (bins < stop[:, None])).astype(float)


def linear_queries(k, T, workload, seed):
    centers, widths = window(T, workload, seed)
    in_window = np.abs((np.arange(k) + 0.5) / k - centers[:, None]) <= widths[:, None] / 2
    return _rng(seed, 409, k).random((T, k)) * in_window


def generate_queries(kind, k, T, workload, seed):
    """Query matrix V of shape (T, k); row t - 1 is the query of round t."""
    if kind == "range":
        return range_queries(k, T, workload, seed)
    if kind == "linear":
        return linear_queries(k, T, workload, seed)
    raise ValueError(f"unknown query class {kind!r}")


def box_queries(shape, T, workload, seed):
    """Box queries on a grid: shape = (k,) for one attribute, (k1, k2) for two.

    Returns V of shape (T, k), where the cells of a two-attribute grid are
    numbered row by row (cell i1 * k2 + i2), and bounds of shape (T, 2 d) with
    the box of each round as [lo_1, hi_1, lo_2, hi_2] in the unit cube, aligned
    to cell boundaries. The baselines take the bounds as input. On one
    attribute the queries are those of range_queries."""
    shape = tuple(int(s) for s in shape)
    starts, stops = [], []
    for axis, k_axis in enumerate(shape):
        start, stop = _covered_bins(*range_intervals(T, workload, seed + SECOND_AXIS * axis), k_axis)
        starts.append(start)
        stops.append(stop)
    V = np.zeros((T,) + shape)
    for t in range(T):
        V[(t,) + tuple(slice(starts[a][t], stops[a][t]) for a in range(len(shape)))] = 1.0
    bounds = np.column_stack([col for a, k_axis in enumerate(shape)
                              for col in (starts[a] / k_axis, stops[a] / k_axis)])
    return V.reshape(T, -1), bounds
