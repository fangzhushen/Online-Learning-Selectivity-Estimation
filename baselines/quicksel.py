"""QuickSel (Park et al., SIGMOD 2020) as a query-feedback baseline.

run_quicksel writes a query stream to a temporary CSV file, runs QuickSelStream
(the Java driver in quicksel/, built by setup.sh against the implementation of
the authors) in a subprocess and returns the predictions of every policy with
the timings measured by the driver.

    frozen    one fit on rounds 1..warmup
    periodic  the same initial fit; after the selectivity of round r > warmup is
              revealed, if r - warmup is a multiple of period and r < T, a new
              fit on rounds 1..r, which answers from round r + 1 on

A fit follows the experiment drivers of the authors: a new QuickSel object on
the unit cube, the assertion that the whole domain has selectivity 1, one
assertion per observed query, then the weights are computed. The number of
subpopulations is the rule of the released code, min(4 n, 100000) for n
observed queries, unless max_vars is given. The released code has no
incremental update, so every refit starts from scratch.
"""

import json
import os
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

BUILD_DIR = Path(__file__).resolve().parent / "quicksel" / "build"
POLICIES = ("frozen", "periodic")


class QuickSelError(RuntimeError):
    """The Java driver is not built, exited with an error, or ran out of time."""


def check_built():
    """Paths recorded by setup.sh: the java binary, the classpath and, optionally,
    a directory with the native libraries that jblas needs."""
    env_file = BUILD_DIR / "runtime.env"
    if not env_file.is_file() or not (BUILD_DIR / "classes" / "QuickSelStream.class").is_file():
        raise QuickSelError("the QuickSel driver is not built; run baselines/setup.sh")
    runtime = dict(line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line)
    for path in [runtime["JAVA"], *runtime["CLASSPATH"].split(":")]:
        if not Path(path).exists():
            raise QuickSelError(f"{path} recorded by setup.sh no longer exists; run baselines/setup.sh again")
    return runtime


def run_quicksel(bounds, labels, *, warmup=40, period=20, max_vars=0, seed=0, policies=POLICIES,
                 timeout=None, heap="4g"):
    """Run QuickSel on a query stream.

    bounds    (T, 2 d) array laid out [lo_1, hi_1, lo_2, hi_2, ...], boxes in the unit cube
    labels    (T,) true selectivities
    max_vars  0: min(4 n, 100000) subpopulations, the rule of the released code;
              M > 0: min(4 n, M)
    seed      seed of the sampler of QuickSel; the fit that ends at round r uses seed + 1009 r
    timeout   seconds for the whole Java process (None: no limit)
    heap      heap limit of the JVM; a fit holds several dense m x m matrices, m = subpopulations

    Returns {policy: {"predictions": (T - warmup,) clipped to [0, 1], "raw_predictions",
    "n_fits", "fit_seconds", "prediction_seconds", "n_params", ...}}.
    """
    bounds = np.clip(np.asarray(bounds, dtype=float), 0.0, 1.0)
    labels = np.clip(np.asarray(labels, dtype=float), 0.0, 1.0)
    total, dim = len(labels), bounds.shape[1] // 2
    rows = np.hstack([bounds[:, 0::2], bounds[:, 1::2], labels[:, None]])   # the driver reads lo_1..lo_d, hi_1..hi_d, label
    policies = tuple(policies)
    runtime = check_built()

    with tempfile.TemporaryDirectory(prefix="quicksel_") as tmp:
        tmp = Path(tmp)
        header = ",".join([f"lo_{j + 1}" for j in range(dim)] + [f"hi_{j + 1}" for j in range(dim)] + ["label"])
        with open(tmp / "rounds.csv", "w") as handle:
            handle.write(header + "\n")
            for row in rows:
                handle.write(",".join(repr(float(v)) for v in row) + "\n")
        command = [
            runtime["JAVA"], "-XX:ActiveProcessorCount=1", f"-Xmx{heap}",
            "-Djava.awt.headless=true", f"-Djava.io.tmpdir={tmp}", f"-Dquicksel.seed={int(seed)}",
            "-cp", runtime["CLASSPATH"], "QuickSelStream",
            "--in", str(tmp / "rounds.csv"), "--dim", str(dim), "--warmup", str(int(warmup)),
            "--period", str(int(period)), "--window", "0", "--max-vars", str(int(max_vars)),
            "--seed", str(int(seed)), "--policies", ",".join(policies),
            "--out", str(tmp / "predictions.csv"), "--timing", str(tmp / "timing.json"), "--watch-stdin",
        ]
        env = dict(os.environ)
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[name] = "1"
        if runtime.get("NATIVE_LIB_DIR"):
            inherited = env.get("LD_LIBRARY_PATH")
            env["LD_LIBRARY_PATH"] = runtime["NATIVE_LIB_DIR"] + (":" + inherited if inherited else "")
        # The driver exits when its standard input is closed, so the JVM does not
        # outlive this process if it is killed during a long run.
        stdin_read, stdin_write = os.pipe()
        started = time.perf_counter()
        try:
            proc = subprocess.run(command, env=env, stdin=stdin_read, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise QuickSelError(f"QuickSel did not finish within {timeout} s (T={total}, d={dim})") from None
        finally:
            os.close(stdin_read)
            os.close(stdin_write)
        process_seconds = time.perf_counter() - started
        if proc.returncode != 0:
            tail = "\n".join(proc.stderr.strip().splitlines()[-25:])
            raise QuickSelError(f"QuickSelStream exited with code {proc.returncode} (T={total}, d={dim})\n{tail}")
        table = np.loadtxt(tmp / "predictions.csv", delimiter=",", skiprows=1, ndmin=2)
        timing = json.loads((tmp / "timing.json").read_text())

    if table.shape != (total - warmup, len(policies) + 1):
        raise QuickSelError("unexpected layout of the predictions written by the driver")
    result = {}
    for column, name in enumerate(policies, start=1):
        info = timing["policies"][name]
        raw = table[:, column].copy()
        if info["failed_fits"] or info["nonfinite"]:
            warnings.warn(f"QuickSel ({name}): {info['failed_fits']} refits failed (the previous model was kept), "
                          f"{info['nonfinite']} non-finite answers were replaced by 0")
        result[name] = {
            "raw_predictions": raw,
            "predictions": np.clip(raw, 0.0, 1.0),
            "n_fits": int(info["n_fits"]),
            "fit_seconds": float(info["fit_seconds"]),
            "prediction_seconds": float(info["prediction_seconds"]),
            "n_params": int(info["n_params"]),
            "failed_fits": int(info["failed_fits"]),
            "process_seconds": process_seconds,
        }
    return result
