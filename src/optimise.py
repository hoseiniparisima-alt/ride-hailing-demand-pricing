"""Step 3: the same processing step written twice, as a Python loop and vectorised.

The step is the core of the pipeline: count trips per (pickup zone, hour).
Both versions run on the same sample of trips and must give identical counts.
"""
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import N_ZONES, RAW, RESULTS, SEED, TRIP_FILES

SAMPLE = 1_000_000


def count_loop(zones, times):
    """Slow version: visit every trip, work out its hour, add one to a dictionary."""
    counts = defaultdict(int)
    for zone, t in zip(zones, times):
        hour = t.replace(minute=0, second=0, microsecond=0)
        counts[(zone, hour)] += 1
    return counts


def count_vectorised(zones, times):
    """Fast version: turn (zone, hour) into one integer code and count codes with NumPy."""
    hours = times.to_numpy().astype("datetime64[h]").astype("int64")
    h0 = hours.min()
    codes = (hours - h0) * (N_ZONES + 3) + zones.to_numpy()
    uniq, n = np.unique(codes, return_counts=True)
    return uniq // (N_ZONES + 3) + h0, uniq % (N_ZONES + 3), n


def benchmark(repeats=3):
    first = next(iter(TRIP_FILES.values()))
    df = (pq.read_table(RAW / first, columns=["pickup_datetime", "PULocationID"]).to_pandas()
            .sample(SAMPLE, random_state=SEED).reset_index(drop=True))
    zones, times = df["PULocationID"], df["pickup_datetime"]

    t0 = time.perf_counter()
    slow = count_loop(zones.tolist(), times.tolist())
    t_loop = time.perf_counter() - t0

    t_vec = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        hours, zone_ids, n = count_vectorised(zones, times)
        t_vec.append(time.perf_counter() - t0)
    t_vec = min(t_vec)

    fast = {(int(z), pd.Timestamp(int(h), unit="h")): int(c) for h, z, c in zip(hours, zone_ids, n)}
    assert fast == dict(slow), "the two versions disagree"

    out = {"sample_trips": SAMPLE, "groups": len(fast), "loop_seconds": round(t_loop, 3),
           "vectorised_seconds": round(t_vec, 4), "speed_up": round(t_loop / t_vec, 1)}
    json.dump(out, open(RESULTS / "optimisation.json", "w"), indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
