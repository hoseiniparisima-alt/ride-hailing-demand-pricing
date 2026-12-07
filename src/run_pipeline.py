"""Run every step in order. From the repository root:  python src/run_pipeline.py"""
import json

from config import RESULTS
from download import download_all
from forecast import evaluate
from maps import draw
from optimise import benchmark
from prepare import prepare
from pricing import analyse

if __name__ == "__main__":
    download_all()
    counts = prepare()
    speed = benchmark()
    fc = evaluate()
    price = analyse()
    maps = draw()
    json.dump(maps, open(RESULTS / "hotspots.json", "w"), indent=2, ensure_ascii=False)
    best = min(fc["models"], key=lambda m: m["mae"])
    print(f"\nTotal trips: {counts['total_trips']:,}")
    print(f"Best model: {best['model']}, MAE {best['mae']:.2f}, {best['improvement_pct']:.1f}% better than the baseline")
    print(f"Loop vs vectorised speed-up: {speed['speed_up']}x")
    print(f"Driver share of fare: {price['driver_share']:.1%}")
