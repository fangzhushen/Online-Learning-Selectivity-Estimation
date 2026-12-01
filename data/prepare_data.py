"""Rebuild the files in data/ from the raw datasets.

    python data/prepare_data.py --taxi <dir with the 24 monthly parquet files> \
                                --power <power csv> --forest <forest csv>

Any subset of the three options can be given. See data/README.md for where to
get the raw files. The Taxi part needs duckdb and about 8 GB of memory, the
other two need pandas. With the files we used (checksums of the Taxi files are
in data/taxi/meta.json) the output is identical to the arrays in this folder.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K = 200           # bins of the one-attribute histograms
SIDE = 32         # cells per attribute of the two-attribute grids
TAXI_SIDES = (8, 16, 32)         # the smaller grids are only used by experiments/cost.py

# Taxi: trip_distance is recorded in multiples of 0.01 mile, so these edges
# never coincide with a recorded value.
TAXI_EDGES = np.arange(K + 1) * 0.1 + 0.005
FIRST_DAY, END, DAYS = "2019-01-01", "2021-01-01", 731
# 99th percentiles of trip_distance (miles) and fare_amount (dollars): on the
# grid, both attributes are clipped at these values and divided by them.
CLIP_DISTANCE, CLIP_FARE = 19.22, 52.0
# Power: Global_active_power is recorded in multiples of 0.002 kW, minimum 0.076.
POWER_EDGES = np.arange(K + 1) * 0.02 + 0.075
# Forest: Elevation is an integer number of metres in [1859, 3858].
FOREST_EDGES = np.arange(K + 1) * 10.0 + 1858.5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def on_grid(values, step):
    return np.allclose(np.round(values / step), values / step, atol=1e-6)


def joint_histogram(x, y, side):
    """Histogram of points in the unit square on side x side cells, as fractions."""
    counts = np.histogram2d(x, y, bins=(side, side), range=((0, 1), (0, 1)))[0]
    return counts / counts.sum()


def write_meta(out, meta):
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def prepare_taxi(raw, out):
    import duckdb

    files = [raw / f"yellow_tripdata_{y}-{m:02d}.parquet" for y in (2019, 2020) for m in range(1, 13)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing in {raw}: {', '.join(missing)}")
    src = "read_parquet([" + ", ".join(f"'{f}'" for f in files) + "])"
    con = duckdb.connect()
    days = (f"tpep_pickup_datetime >= TIMESTAMP '{FIRST_DAY}' AND tpep_pickup_datetime < TIMESTAMP '{END}'")
    day = f"date_diff('day', DATE '{FIRST_DAY}', CAST(tpep_pickup_datetime AS DATE))"

    # one attribute, static: all trips with a positive distance
    valid = "trip_distance IS NOT NULL AND isfinite(trip_distance) AND trip_distance > 0"
    d = con.execute(f"SELECT trip_distance FROM {src} WHERE {valid}").fetchnumpy()["trip_distance"]
    if not on_grid(d, 0.01):
        raise SystemExit("trip_distance is not on the 0.01-mile grid, the bin edges are not safe")
    counts = np.histogram(d, bins=TAXI_EDGES)[0].astype(np.int64)
    trips = int(d.size)
    del d
    if np.any(counts == 0):
        raise SystemExit(f"empty bins: {np.flatnonzero(counts == 0).tolist()}")

    # one attribute, dynamic: one histogram per pickup date
    q = con.execute(f"SELECT {day} AS day, trip_distance FROM {src} WHERE {valid} AND {days}").fetchnumpy()
    daily = np.histogram2d(q["day"].astype(np.int64), q["trip_distance"],
                           bins=(np.arange(DAYS + 1) - 0.5, TAXI_EDGES))[0].astype(np.int64)
    del q

    # two attributes, static: trips with a positive distance and a positive fare
    valid2 = valid + " AND fare_amount IS NOT NULL AND isfinite(fare_amount) AND fare_amount > 0"
    q = con.execute(f"SELECT least(trip_distance,{CLIP_DISTANCE})/{CLIP_DISTANCE} AS x, "
                    f"least(fare_amount,{CLIP_FARE})/{CLIP_FARE} AS y FROM {src} WHERE {valid2}").fetchnumpy()
    grid_trips = int(q["x"].size)
    grids = {side: joint_histogram(q["x"], q["y"], side) for side in TAXI_SIDES}
    del q

    # two attributes, dynamic: one grid per pickup date
    def cell(col, clip):
        return f"least(CAST(floor({SIDE} * least({col}, {clip}) / {clip}) AS INTEGER), {SIDE - 1})"

    q = con.execute(f"SELECT {day} AS d, {cell('trip_distance', CLIP_DISTANCE)} AS i, "
                    f"{cell('fare_amount', CLIP_FARE)} AS j, count(*) AS n "
                    f"FROM {src} WHERE {valid2} AND {days} GROUP BY ALL").fetchnumpy()
    daily_grid = np.zeros((DAYS, SIDE * SIDE), dtype=np.int64)
    daily_grid[q["d"].astype(np.int64), q["i"].astype(np.int64) * SIDE + q["j"].astype(np.int64)] = q["n"]

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "counts.npy", counts)
    np.save(out / "daily_counts.npy", daily)
    for side, hist in grids.items():
        np.save(out / f"grid_{side}x{side}.npy", hist)
    np.save(out / f"daily_grid_{SIDE}x{SIDE}.npy", daily_grid)
    write_meta(out, {
        "source": "NYC TLC yellow taxi trip records, 2019-01 to 2020-12",
        "attribute": "trip_distance in miles; trips with a missing or non-positive distance are dropped",
        "bins": "bin j covers (0.1 j + 0.005, 0.1 (j + 1) + 0.005], j = 0, ..., 199",
        "counts": "counts.npy, shape (200,): number of trips per bin",
        "daily_counts": "daily_counts.npy, shape (731, 200): number of trips per pickup date and bin, "
                        "row i is 2019-01-01 + i days",
        "trips": trips,
        "trips_in_bins": int(counts.sum()),
        "trips_in_bins_daily": int(daily.sum()),
        "grid": {
            "attributes": ["trip_distance", "fare_amount"],
            "cells": "x = min(v, c) / c per attribute with c = 19.22 miles and 52 dollars (99th percentiles); "
                     "equal-width cells on [0, 1], cell index = side * distance_cell + fare_cell",
            "files": "grid_<side>x<side>.npy, shape (side, side): fraction of the trips per cell; "
                     "daily_grid_32x32.npy, shape (731, 1024): number of trips per pickup date and cell",
            "records": grid_trips,
            "records_daily": int(daily_grid.sum()),
        },
        "raw_files_sha256": {f.name: sha256(f) for f in files},
    })
    print(f"taxi: {trips:,} trips, {counts.sum():,} within 20 miles; {grid_trips:,} with a positive fare; "
          f"{daily.sum(axis=1).min():,} to {daily.sum(axis=1).max():,} trips per day")


def prepare_table(csv, out, name, attribute, edges, step, second, drop_negative):
    """One-attribute counts and the two-attribute grid of a CSV table."""
    import pandas as pd

    frame = pd.read_csv(csv, usecols=[attribute, second])
    x = pd.to_numeric(frame[attribute], errors="coerce").to_numpy(float)
    y = pd.to_numeric(frame[second], errors="coerce").to_numpy(float)

    values = x[np.isfinite(x)]
    if drop_negative:
        values = values[values >= 0.0]
    if not on_grid(values, step):
        raise SystemExit(f"{attribute} is not on the {step} grid, the bin edges are not safe")
    counts = np.histogram(values, bins=edges)[0].astype(np.int64)

    keep = np.isfinite(x) & np.isfinite(y)
    if drop_negative:
        keep &= (x >= 0) & (y >= 0)
    x, y = x[keep], y[keep]
    ranges = {attribute: [float(x.min()), float(x.max())], second: [float(y.min()), float(y.max())]}
    x, y = (x - x.min()) / (x.max() - x.min()), (y - y.min()) / (y.max() - y.min())

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "counts.npy", counts)
    np.save(out / f"grid_{SIDE}x{SIDE}.npy", joint_histogram(x, y, SIDE))
    write_meta(out, {
        "source": name,
        "attribute": attribute,
        "bins": f"bin j covers ({edges[1] - edges[0]:g} j + {edges[0]:g}, {edges[1] - edges[0]:g} (j + 1) + {edges[0]:g}], "
                "j = 0, ..., 199",
        "counts": "counts.npy, shape (200,): number of rows per bin",
        "rows": int(values.size),
        "rows_in_bins": int(counts.sum()),
        "grid": {
            "attributes": [attribute, second],
            "cells": "min-max normalization per attribute; equal-width cells on [0, 1], "
                     "cell index = 32 * first_attribute_cell + second_attribute_cell",
            "files": "grid_32x32.npy, shape (32, 32): fraction of the rows per cell",
            "ranges": ranges,
            "records": int(x.size),
        },
    })
    print(f"{out.name}: {values.size:,} rows, {counts.sum():,} in the 200 bins; {x.size:,} rows on the grid")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taxi", type=Path, help="directory with yellow_tripdata_2019-01.parquet, ..., yellow_tripdata_2020-12.parquet")
    ap.add_argument("--power", type=Path, help="CSV of the household power consumption table")
    ap.add_argument("--forest", type=Path, help="CSV of the forest cover type table")
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    if not (args.taxi or args.power or args.forest):
        ap.error("give at least one of --taxi, --power, --forest")
    if args.taxi:
        prepare_taxi(args.taxi, args.out / "taxi")
    if args.power:
        prepare_table(args.power, args.out / "power", "UCI Individual Household Electric Power Consumption",
                      "Global_active_power", POWER_EDGES, 0.002, "Voltage", drop_negative=True)
    if args.forest:
        prepare_table(args.forest, args.out / "forest", "UCI Covertype",
                      "Elevation", FOREST_EDGES, 1.0, "Horizontal_Distance_To_Roadways", drop_negative=False)


if __name__ == "__main__":
    main()
