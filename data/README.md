# Data

The processed data of the three datasets. Everything the experiments read is in
this folder, so the raw files are only needed to rebuild it.

| folder | dataset | one attribute (200 bins) | two attributes (32 x 32 cells) |
|---|---|---|---|
| `taxi/` | NYC yellow-taxi trips of 2019 and 2020, 108.2M trips | `trip_distance`, bins of 0.1 mile | `trip_distance`, `fare_amount` |
| `power/` | UCI household electric power consumption, 2.0M rows | `Global_active_power`, bins of 0.02 kW | `Global_active_power`, `Voltage` |
| `forest/` | UCI forest cover type, 581K rows | `Elevation`, bins of 10 m | `Elevation`, `Horizontal_Distance_To_Roadways` |

Files:

- `counts.npy`, shape (200,): number of tuples per bin. The bin edges are placed
  between the recorded values of the attribute, so no tuple lies on an edge (for
  Taxi, bin j is (0.1j + 0.005, 0.1(j+1) + 0.005] miles). The database with
  support size k is the normalized histogram of the first k bins.
- `grid_32x32.npy`, shape (32, 32): fraction of the tuples per cell of the grid
  over two attributes. For Taxi, both attributes are clipped at their 99th
  percentile (19.22 miles, 52 dollars); for Power and Forest, they are min-max
  normalized. `taxi/` also has the grids with 8 and 16 cells per attribute,
  which only `experiments/cost.py` uses.
- `taxi/daily_counts.npy`, shape (731, 200), and `taxi/daily_grid_32x32.npy`,
  shape (731, 1024): the same counts for every pickup date from 2019-01-01 to
  2020-12-31. In the dynamic database, round t uses the trips of day t, where
  day 1 is 2019-01-01, so T = 500 ends on 2020-05-14.
- `meta.json`: attributes, bins, numbers of tuples and, for Taxi, the SHA-256
  checksums of the raw files we downloaded.

## Rebuilding from the raw files

The Taxi trips are the TLC trip records
(https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), 1.6 GB:

    mkdir -p data/raw/taxi
    for y in 2019 2020; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
      curl -o data/raw/taxi/yellow_tripdata_$y-$m.parquet \
        https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_$y-$m.parquet
    done; done

For Power and Forest we used the CSV files of the benchmark of Wang et al.,
"Are We Ready For Learned Cardinality Estimation?" (PVLDB 2021), which are
linked from https://github.com/sfu-db/AreCELearnedYet (`power7/original.csv`
and `forest10/original.csv` in their archive). They hold the numerical columns
of the two UCI datasets with a header line.

    python data/prepare_data.py --taxi data/raw/taxi \
        --power <path>/power7/original.csv --forest <path>/forest10/original.csv

The script needs duckdb and pandas, and about 8 GB of memory for Taxi. With
these inputs it reproduces the arrays in this folder exactly.
