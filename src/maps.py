"""Step 6: maps of where demand is, by time of day, plus price per mile by zone."""
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LogNorm

from config import FIGURES, PROCESSED, RAW, RESULTS, ZONE_SHAPES

PERIODS = {"Night (00–06)": range(0, 6), "Morning (06–12)": range(6, 12),
           "Afternoon (12–18)": range(12, 18), "Evening (18–24)": range(18, 24)}


def load_zones():
    """The 263 taxi zone shapes, one per LocationID."""
    zones = gpd.read_file(f"zip://{RAW / ZONE_SHAPES}!taxi_zones/taxi_zones.shp")
    assert zones["LocationID"].is_unique and len(zones) == 263
    return zones


def demand_by_period():
    d = pd.read_parquet(PROCESSED / "hourly_demand.parquet")
    hour = d["hour_start"].dt.hour
    out = {}
    for name, hrs in PERIODS.items():
        out[name] = d[hour.isin(hrs)].groupby("zone")["trips"].mean()   # average pickups per hour
    return pd.DataFrame(out)


def draw():
    zones = load_zones()
    per = demand_by_period()
    g = zones.merge(per, left_on="LocationID", right_index=True, how="left")
    vmax = per.max().max()
    norm = LogNorm(vmin=1, vmax=vmax)

    fig, axes = plt.subplots(2, 2, figsize=(12, 12.5), constrained_layout=True)
    for ax, name in zip(axes.ravel(), PERIODS):
        g.plot(column=g[name].clip(lower=1), ax=ax, cmap="magma_r", norm=norm, edgecolor="white", linewidth=0.15)
        top = g.nlargest(3, name)
        for _, r in top.iterrows():
            p = r.geometry.representative_point()
            ax.annotate(r["zone"], (p.x, p.y), fontsize=7.5, ha="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.set_title(f"{name}: {per[name].sum():,.0f} pickups per hour city-wide", fontsize=11)
        ax.set_axis_off()
    sm = plt.cm.ScalarMappable(norm=norm, cmap="magma_r")
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.03, pad=0.01, aspect=50)
    cb.set_label("average pickups per hour in the zone (log scale); the three busiest zones are labelled")
    fig.suptitle("Ride-hailing demand hot spots by time of day, NYC, Jan–Mar 2025", fontsize=14)
    plt.savefig(FIGURES / "01_demand_hotspots.png", dpi=150, bbox_inches="tight")
    plt.close()

    price = pd.read_csv(RESULTS / "pricing_by_zone.csv", index_col=0)
    g2 = zones.merge(price[["fare_per_mile", "driver_share"]], left_on="LocationID", right_index=True, how="left")
    g2["driver_share"] *= 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, col, cmap, title in [(axes[0], "fare_per_mile", "YlOrRd", "Fare per mile ($) by pickup zone"),
                                 (axes[1], "driver_share", "Blues", "Driver share of fare (%) by pickup zone")]:
        lo, hi = g2[col].quantile([0.02, 0.98])
        g2.plot(column=col, ax=ax, cmap=cmap, vmin=lo, vmax=hi, edgecolor="white", linewidth=0.15, legend=True,
                legend_kwds={"shrink": 0.6}, missing_kwds={"color": "#e6e6e6"})
        ax.set_title(title)
        ax.set_axis_off()
    fig.text(0.5, 0.1, "Grey zones have fewer than 5,000 usable trips.", ha="center", fontsize=8)
    plt.savefig(FIGURES / "04_pricing_by_zone.png", dpi=150, bbox_inches="tight")
    plt.close()
    top = {name: g.nlargest(5, name)[["zone", "borough", name]].round(1).values.tolist() for name in PERIODS}
    return {"city_pickups_per_hour": per.sum().round(0).to_dict(), "top_zones": top}


if __name__ == "__main__":
    print(draw())
