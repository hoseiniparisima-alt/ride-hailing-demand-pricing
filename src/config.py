"""Paths and settings shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
for _d in (RAW, PROCESSED, FIGURES, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

TLC = "https://d37ci6vzurychx.cloudfront.net"
MONTHS = ["2025-01", "2025-02", "2025-03"]
START, END = "2025-01-01", "2025-04-01"          # END is exclusive
TRIP_FILES = {m: f"fhvhv_tripdata_{m}.parquet" for m in MONTHS}
ZONE_SHAPES, ZONE_LOOKUP = "taxi_zones.zip", "taxi_zone_lookup.csv"

COLUMNS = ["pickup_datetime", "PULocationID", "DOLocationID", "trip_miles",
           "trip_time", "base_passenger_fare", "driver_pay"]
N_ZONES = 263                                     # TLC taxi zones 1..263 (264/265 = unknown / outside NYC)
SEED = 42
DST_GAP = "2025-03-09 02:00"                      # clocks went forward: this local hour does not exist
