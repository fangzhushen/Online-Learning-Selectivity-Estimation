"""NeuroCDF and MSCN as query-feedback baselines.

Both use the model code of Wu et al. (repos/selectivity_generalization, fetched
by setup.sh), which is loaded unchanged:

  NeuroCDF  the MLP of synthetic_data/model.py as a cumulative distribution
            function F. An interval [a, b] is answered by F(b) - F(a) and a box
            on two attributes by inclusion-exclusion over its four corners. The
            values of F at the ends of the domain are learned, not fixed.
  MSCN      the predicate-only set-convolution model of single_table/mscn/model.py.
            A box is a set of predicates (attribute >= a, attribute <= b), each
            encoded as [one-hot attribute, >=, <=, value].

A fit trains a new model of 64 hidden units from scratch on the observed
(box, selectivity) pairs: full-batch Adam, 1000 steps, learning rate 1e-3,
squared error on the selectivity. Predictions are returned as the model gives
them; the caller clips them to [0, 1].
"""

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent / "repos" / "selectivity_generalization"
SOURCES = {"NeuroCDF": ("synthetic_data/model.py", "MLP"), "MSCN": ("single_table/mscn/model.py", "SetConv")}


def _model_class(name):
    relative, class_name = SOURCES[name]
    path = REPO / relative
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run baselines/setup.sh first")
    module_name = f"_baseline_{name.lower()}"
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)  # leaves no __pycache__ in the repository
        sys.modules[module_name] = module
    return getattr(sys.modules[module_name], class_name)


class NeuralBaseline:
    """name: NeuroCDF or MSCN; dims: number of attributes (1 or 2).

    bounds has one row [a, b] per query for one attribute and [a1, b1, a2, b2]
    for two, in the unit cube."""

    def __init__(self, name, dims=1, seed=0, hidden=64, steps=1000, lr=1e-3):
        if name not in SOURCES or dims not in (1, 2):
            raise ValueError("name must be NeuroCDF or MSCN and dims 1 or 2")
        self.name, self.dims, self.seed = name, dims, int(seed)
        self.hidden, self.steps, self.lr = hidden, steps, lr
        self.model = None

    def _encode(self, bounds):
        b = torch.from_numpy(np.asarray(bounds, dtype=np.float32))
        n = len(b)
        if self.name == "NeuroCDF":
            if self.dims == 1:
                return (b.reshape(-1, 1),)                       # a, b of every query
            a1, b1, a2, b2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
            corners = torch.stack([torch.stack([b1, b2], 1), torch.stack([a1, b2], 1),
                                   torch.stack([b1, a2], 1), torch.stack([a1, a2], 1)], 1)
            return (corners.reshape(-1, 2),)
        if self.dims == 1:
            pred = torch.zeros((n, 2, 4), dtype=torch.float32)
            pred[:, :, 0] = 1.0   # the attribute
            pred[:, 0, 1] = 1.0   # >= a
            pred[:, 1, 2] = 1.0   # <= b
            pred[:, :, 3] = b
            return pred, torch.ones((n, 2, 1), dtype=torch.float32)
        pred = torch.zeros((n, 4, 5), dtype=torch.float32)
        pred[:, 0, 0] = pred[:, 1, 0] = 1.0   # first attribute
        pred[:, 2, 1] = pred[:, 3, 1] = 1.0   # second attribute
        pred[:, 0, 2] = pred[:, 2, 2] = 1.0   # >=
        pred[:, 1, 3] = pred[:, 3, 3] = 1.0   # <=
        pred[:, 0, 4], pred[:, 1, 4], pred[:, 2, 4], pred[:, 3, 4] = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        return pred, torch.ones((n, 4, 1), dtype=torch.float32)

    def _forward(self, inputs):
        out = self.model(*inputs)
        if self.name == "MSCN":
            return out.reshape(-1)
        if self.dims == 1:
            ends = out.reshape(-1, 2)
            return ends[:, 1] - ends[:, 0]
        c = out.reshape(-1, 4)
        return c[:, 0] - c[:, 1] - c[:, 2] + c[:, 3]

    def fit(self, bounds, labels):
        torch.set_num_threads(1)
        model_class = _model_class(self.name)
        features = self.dims if self.name == "NeuroCDF" else self.dims + 3   # MSCN: attribute (one-hot), >=, <=, value
        # The constructor of the MLP calls random.seed(42); keep the global
        # generators of Python and torch as they were.
        state = random.getstate()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                self.model = model_class(features, self.hidden).to(device="cpu", dtype=torch.float32)
        finally:
            random.setstate(state)
        self.model.train()
        inputs = self._encode(bounds)
        target = torch.from_numpy(np.asarray(labels, dtype=np.float32))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = torch.nn.MSELoss()
        for _ in range(self.steps):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(self._forward(inputs), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{self.name}: the training loss is not finite")
            loss.backward()
            optimizer.step()
        self.model.eval()
        return self

    def predict(self, bounds):
        with torch.no_grad():
            return self._forward(self._encode(bounds)).cpu().numpy().copy()
