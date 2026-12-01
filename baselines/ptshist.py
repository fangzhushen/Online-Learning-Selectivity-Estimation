"""PtsHist (Hu et al., SIGMOD 2022) as a query-feedback baseline.

Uses the estimator of the authors (repos/Selectivity/src, fetched by setup.sh)
unchanged: HDPointEstimator with the NNLS trainer, at most 400 weighted points
and alpha = 0.5. A fit builds a new estimator from the observed (box,
selectivity) pairs. Predictions are returned as the estimator gives them; its
objective only asks softly for a total mass of one, so they may leave [0, 1]
and the caller clips them.
"""

import builtins
import importlib.util
import io
import random
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

SOURCE_DIR = Path(__file__).resolve().parent / "repos" / "Selectivity" / "src"


def _nnls(a, b, maxiter):
    # the source passes maxiter by position, which newer SciPy versions reject
    return nnls(a, b, maxiter=maxiter)


def _load_source():
    """The modules geometry, utility and hdpoint_estimator of the authors, loaded
    under private names. They import each other by absolute name, so the imports
    are resolved here instead of through sys.path."""
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"{SOURCE_DIR} not found; run baselines/setup.sh first")
    modules = {}

    def private_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in modules:
            return modules[name]
        return builtins.__import__(name, globals, locals, fromlist, level)

    for name in ("geometry", "utility", "hdpoint_estimator"):
        path = SOURCE_DIR / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"_ptshist_{name}", path)
        module = importlib.util.module_from_spec(spec)
        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=private_import)
        exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), module.__dict__)
        modules[name] = module
    geometry = modules["geometry"]
    # Hypercube.__init__ calls random.seed(2022). Give the module its own
    # generator so that the global one is left alone; fit() seeds it.
    geometry.random = random.Random()
    estimator = modules["hdpoint_estimator"]
    estimator.nnls = _nnls
    return estimator, geometry


class _Zero(float):
    """A zero label for which 0 / 0 is 0. The source divides every label by the
    sum of the labels when it proposes candidate points."""

    def __truediv__(self, denominator):
        if self == 0.0 and denominator == 0.0:
            return 0.0
        return float(self) / denominator


class PtsHistBaseline:
    """dims: number of attributes (1 or 2). bounds has one row [a, b] per query
    for one attribute and [a1, b1, a2, b2] for two, in the unit cube."""

    def __init__(self, dims=1, seed=0, budget=400, alpha=0.5):
        self.dims, self.seed, self.budget, self.alpha = dims, int(seed), int(budget), float(alpha)
        self._estimator = None
        self._geometry = None

    def _cube(self, row):
        return self._geometry.Hypercube(self.dims, [float(x) for x in row[0::2]], [float(x) for x in row[1::2]])

    def fit(self, bounds, labels):
        bounds = np.asarray(bounds, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        source, self._geometry = _load_source()
        root = self._geometry.Hypercube(self.dims, [0.0] * self.dims, [1.0] * self.dims)
        all_zero = bool(np.all(labels == 0.0))
        train = [(self._cube(row), _Zero(0.0) if all_zero else float(label)) for row, label in zip(bounds, labels)]
        estimator = source.HDPointEstimator(root, train, self.dims, "nnls")
        self._geometry.random.seed(self.seed)
        if all_zero:
            # no label mass to place the candidate points by: draw all of them uniformly
            sample_root = root.sample
            root.sample = lambda unused_count: sample_root(self.budget)
        try:
            with redirect_stdout(io.StringIO()):
                estimator.train(threshold=0.0, alpha=self.alpha, buckets_limit=self.budget, query_type="rect")
        finally:
            if all_zero:
                del root.sample
        self._estimator = estimator
        return self

    def predict(self, bounds):
        tree = self._estimator._kd_tree_root
        return np.asarray([tree.estimate(self._cube(row)) for row in np.asarray(bounds, dtype=np.float64)],
                          dtype=np.float64)
