# Selectivity Estimation for Linear Queries via Online Learning

This repository contains the code and data for the experiments of the paper
"Selectivity Estimation for Linear Queries via Online Learning".

The paper studies selectivity estimation from query feedback as an online
learning problem. In every round a query arrives, the algorithm predicts its
selectivity from the earlier queries and their true selectivities, and then the
true selectivity of the query is revealed. The database is a histogram over k
bins that the algorithm never sees. We provide our implementations of the
algorithms (SeqMaxEnt for static databases, ONS and FTRL for dynamic
databases), the datasets and query workloads, and the scripts that produce the
results of the experimental section.

## Project Structure

- `online_selectivity/`: the algorithms and their inputs.
  - `seqmaxent.py`: SeqMaxEnt (Algorithm 1 of the paper).
  - `dynamic.py`: ONS and FTRL, and the best fixed histogram in hindsight, against which regret is measured.
  - `queries.py`: the query workloads (abrupt and oscillating) with range, linear and box queries.
  - `datasets.py`: loads the databases from `data/`.
- `data/`: the processed datasets (Taxi, Power, Forest) and the script that rebuilds them from the raw files. See `data/README.md`.
- `experiments/`: one script per experiment, see below.
- `baselines/`: adapters that run NeuroCDF, MSCN, PtsHist and QuickSel in our protocol, and `setup.sh`, which fetches their code.
- `requirements.txt`: the required Python packages.
- `results/`: created by the scripts; all outputs go there.

## Getting Started

The algorithms and all experiments on them need Python 3 with numpy, scipy and
matplotlib:

```bash
pip install -r requirements.txt
```

`requirements.txt` also lists torch (needed only for the baselines) and duckdb
and pandas (needed only to rebuild the data); remove them if you do not need
these parts. No dataset has to be downloaded: the histograms that the
experiments use are in `data/` (7 MB).

We used Python 3.12, numpy 1.26.4 and scipy 1.13.1 on an Intel Core i7-12700K
with 64 GB of memory. With these versions the scripts reproduce the numbers of
the paper exactly. All scripts are run from the root of the repository, and
`--help` lists their options.

## Running Experiments

### Regret on real datasets

```bash
python experiments/regret_static.py
python experiments/regret_dynamic.py
```

`regret_static.py` runs SeqMaxEnt on the static Taxi database (add
`--datasets taxi power forest` for all three) and `regret_dynamic.py` runs ONS
under squared loss and FTRL under absolute loss on the dynamic Taxi database,
where the database of round t holds the trips of day t. The defaults are the
settings of the paper: support sizes k = 20, 50, 80, 100, ..., 200, T = 500
rounds, the abrupt and the oscillating workload, linear and range queries, and
five query streams (seeds 0 to 4). Each script writes one JSON line per run to
`results/` and prints the final regret for every k, averaged over the five
streams. With linear queries at k = 200, for example, SeqMaxEnt has
squared-loss regret 0.0964 under the abrupt workload and 0.1713 under the
oscillating one, and ONS has 0.2562 and 0.2628.

The regret along the query stream is stored as well: after every round by
`regret_static.py`, and every 10 rounds at k = 200 by `regret_dynamic.py`,
where the comparator is solved again on each prefix. The first script takes a
few seconds and the second one about a minute.

### Adversarial workloads

```bash
python experiments/adversarial.py
```

runs our algorithms on the randomized instances of the four lower-bound proofs
(static and dynamic databases, squared and absolute loss) and prints the mean
regret next to the lower and the upper bound. The full run takes about ten
minutes on eight cores, because the dynamic instances go up to 100,000 rounds;
`--quick` uses fewer and smaller instances.

### Comparison with other estimators

```bash
python experiments/compare.py static
python experiments/compare.py dynamic
python experiments/report.py
```

`compare.py static` runs SeqMaxEnt, ONS and FTRL on the static Taxi, Power and
Forest databases (k = 200, range queries, T = 500, both workloads, five
streams), and `compare.py dynamic` runs ONS and FTRL on the dynamic Taxi
database. `report.py` prints, for every database and workload, the cumulative
squared and absolute loss and the 90th-percentile q-error over rounds 41 to T,
and the time per stream. On the static Taxi database under the abrupt workload,
SeqMaxEnt has squared loss 0.1334, absolute loss 0.893 and q-error 1.006.

The settings `static2d` and `dynamic2d` are the same comparisons on databases
over two attributes (grids of 32 x 32 cells, box queries). They take much
longer: SeqMaxEnt needs a few minutes for some of the static streams.

To include the baselines, set them up first (next section) and add
`--methods all`:

```bash
python experiments/compare.py static --methods all --workers 8
```

Every baseline is fitted on the first 40 rounds and then refitted on all
observed rounds every 20 rounds; `report.py --frozen` also lists the baselines
without refits. A run can be interrupted and started again, finished streams
are skipped. Use at most as many processes as the machine has physical cores.
The times in the paper were measured with eight single-thread processes, each
pinned to its own core, on an otherwise idle machine.

### Cost per query

```bash
python experiments/cost.py
```

measures the time per query and the size of the state of our algorithms as the
number of cells grows (`--baselines` adds the time of one fit of each
baseline). Run it on an idle machine.

### Plots

```bash
python experiments/plot.py
```

draws the regret curves and the adversarial workloads from the files in
`results/` and writes them to `results/figures/`.

## Baselines

We compare with four estimators that learn from query feedback: NeuroCDF and
MSCN (Wu et al.), PtsHist (Hu et al.) and QuickSel (Park et al.). Their code is
not part of this repository.

```bash
bash baselines/setup.sh
```

clones the repositories of the authors into `baselines/repos/` at the commits
we used and builds a small Java driver for QuickSel. NeuroCDF, MSCN and PtsHist
need torch. QuickSel needs a JDK 8 and Maven; its linear algebra library
(jblas) loads `libgfortran.so.3`, see the comment at the top of `setup.sh` if
your system does not have it. `bash baselines/setup.sh --no-quicksel` skips
QuickSel.

| baseline | source | what we run |
|---|---|---|
| NeuroCDF | https://github.com/shoupzwu/selectivity_generalization | the MLP of `synthetic_data/model.py` as a CDF model |
| MSCN | same repository | the predicate-only model of `single_table/mscn/model.py` |
| PtsHist | https://github.com/huxiao2010/Selectivity | `HDPointEstimator` with the NNLS trainer |
| QuickSel | https://github.com/illinoisdata/quicksel | the released Java implementation |

The code of the authors is used unchanged, with one exception: QuickSel places
its subpopulations with an unseeded random generator, and
`baselines/quicksel/deterministic-sampling.patch` seeds it so that runs can be
repeated. The adapters in `baselines/` only translate a stream of box queries
into the input of each estimator; their docstrings describe the settings.

## Using the Algorithms

All three algorithms have the same interface: `predict(v)` returns the
predicted selectivity of the query vector `v`, and `update(v, sigma)` passes
the true selectivity.

```python
import numpy as np
from online_selectivity import SeqMaxEnt, ONS, FTRL, generate_queries
from online_selectivity import datasets

k, T = 200, 500
w = datasets.static_histogram("taxi", k)            # the database, hidden from the algorithm
V = generate_queries("range", k, T, "abrupt", seed=0)

learner = SeqMaxEnt(k)                              # or ONS(k), FTRL(k, T)
loss = 0.0
for v in V:
    sigma = float(v @ w)                            # true selectivity
    loss += (learner.predict(v) - sigma) ** 2
    learner.update(v, sigma)
print(loss)
```

A query vector has one entry in [0, 1] per bin: 0/1 entries for range and
subset queries, arbitrary weights for linear queries. `learner.w` is the
current estimate of the histogram. SeqMaxEnt assumes that the database does not
change; ONS and FTRL make no such assumption, and FTRL needs the number of
rounds T in advance for its learning rate.
