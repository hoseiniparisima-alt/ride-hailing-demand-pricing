"""Steps 1-2: read the trip files with PyArrow and build the aggregated tables.

Only seven columns are read. Each month is aggregated on its own, so the 60M-row
table never has to sit in memory as one DataFrame.

Outputs (data/processed):
  hourly_demand.parquet   one row per zone and hour, with zero-trip hours filled in
  pricing_cells.parquet   sums of fare, miles, driver pay per zone x weekday x hour
  results/trip_counts.json
"""
import json
import time

import pandas as pd
import pyarrow.parquet as pq

from config import COLUMNS, DST_GAP, END, N_ZONES, PROCESSED, RAW, RESULTS, START, TRIP_FILES


def load_month(name):
    """Read the needed columns of one monthly file into pandas."""
    return pq.read_table(RAW / name, columns=COLUMNS).to_pandas()


def hourly_counts(df):
    """Vectorised count of trips per (pickup zone, hour)."""
    return (df.groupby(["PULocationID", df["pickup_datetime"].dt.floor("h")])
              .size().rename("trips").reset_index()
              .rename(columns={"pickup_datetime": "hour_start"}))


def pricing_valid(df):
    """Trips usable for price ratios: a real distance, a positive fare and driver pay."""
    return ((df["trip_miles"] >= 0.5) & (df["trip_time"] >= 60)
            & (df["base_passenger_fare"] > 0) & (df["driver_pay"] > 0))


def pricing_cells(df):
    """Sums per zone x weekday x hour of day. Every price ratio is built from these sums."""
    ok = df[pricing_valid(df)]
    keys = [ok["PULocationID"].rename("zone"),
            ok["pickup_datetime"].dt.day_of_week.rename("weekday"),
            ok["pickup_datetime"].dt.hour.rename("hour")]
    out = ok.groupby(keys).agg(trips=("trip_miles", "size"), miles=("trip_miles", "sum"),
                               minutes=("trip_time", lambda s: s.sum() / 60),
                               fare=("base_passenger_fare", "sum"), driver_pay=("driver_pay", "sum"),
                               ).reset_index()
    below = (ok["driver_pay"] > ok["base_passenger_fare"]).sum()
    return out, len(ok), int(below)


def full_grid(counts):
    """Zone x hour panel with zero-demand hours filled in.

    02:00-03:00 on 9 March is left out. The clocks went forward, so that local hour
    does not exist; the files still hold a few dozen trips stamped inside it.
    """
    hours = pd.date_range(START, END, freq="h", inclusive="left")
    wide = (counts.pivot_table(index="hour_start", columns="PULocationID", values="trips", aggfunc="sum")
                  .reindex(index=hours, columns=range(1, N_ZONES + 1)).fillna(0))
    wide = wide.drop(index=pd.Timestamp(DST_GAP))
    long = wide.stack().rename("trips").reset_index()
    long.columns = ["hour_start", "zone", "trips"]
    return long.astype({"zone": "int16", "trips": "int32"})


def prepare(force=False):
    out_json = RESULTS / "trip_counts.json"
    if out_json.exists() and (PROCESSED / "hourly_demand.parquet").exists() and not force:
        return json.load(open(out_json))

    t0 = time.perf_counter()
    stats = {"per_file": {}, "total_trips": 0, "in_period": 0, "in_263_zones": 0,
             "pricing_valid": 0, "driver_pay_above_fare": 0}
    counts, cells = [], []
    for month, name in TRIP_FILES.items():
        df = load_month(name)
        stats["per_file"][month] = len(df)
        stats["total_trips"] += len(df)
        df = df[(df["pickup_datetime"] >= START) & (df["pickup_datetime"] < END)]
        stats["in_period"] += len(df)
        df = df[df["PULocationID"].between(1, N_ZONES)]
        stats["in_263_zones"] += len(df)
        counts.append(hourly_counts(df))
        c, n_ok, n_below = pricing_cells(df)
        cells.append(c)
        stats["pricing_valid"] += n_ok
        stats["driver_pay_above_fare"] += n_below
        print(f"{month}: {stats['per_file'][month]:,} trips")
        del df

    demand = full_grid(pd.concat(counts))
    demand.to_parquet(PROCESSED / "hourly_demand.parquet", index=False)
    (pd.concat(cells).groupby(["zone", "weekday", "hour"], as_index=False).sum()
       .to_parquet(PROCESSED / "pricing_cells.parquet", index=False))

    stats["hours"] = int(demand["hour_start"].nunique())
    stats["panel_rows"] = len(demand)
    stats["zones_with_trips"] = int((demand.groupby("zone")["trips"].sum() > 0).sum())
    stats["zero_share_of_panel"] = round(float((demand["trips"] == 0).mean()), 4)
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    stats["trips_in_dst_gap_hour"] = stats["in_263_zones"] - int(demand["trips"].sum())
    assert 0 <= stats["trips_in_dst_gap_hour"] < 1000, "panel does not add up to the trip count"
    json.dump(stats, open(out_json, "w"), indent=2)
    return stats


if __name__ == "__main__":
    print(json.dumps(prepare(force=True), indent=2))
