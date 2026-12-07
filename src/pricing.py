"""Step 5: what riders pay per mile and how much of the fare reaches the driver.

All ratios are ratios of sums (total fare / total miles), so long and short trips
are weighted by their size and single odd trips cannot dominate.
"""
import json

import matplotlib.pyplot as plt
import pandas as pd

from config import FIGURES, PROCESSED, RAW, RESULTS, ZONE_LOOKUP

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MIN_ZONE_TRIPS = 5_000


def ratios(g):
    return pd.DataFrame({"trips": g["trips"], "fare_per_mile": g["fare"] / g["miles"],
                         "driver_share": g["driver_pay"] / g["fare"],
                         "avg_fare": g["fare"] / g["trips"], "avg_miles": g["miles"] / g["trips"]})


def analyse():
    cells = pd.read_parquet(PROCESSED / "pricing_cells.parquet")
    lookup = pd.read_csv(RAW / ZONE_LOOKUP).set_index("LocationID")
    counts = json.load(open(RESULTS / "trip_counts.json"))
    num = ["trips", "miles", "minutes", "fare", "driver_pay"]

    total = cells[num].sum()
    by_hour = ratios(cells.groupby("hour")[num].sum())
    by_day = ratios(cells.groupby("weekday")[num].sum())
    by_day.index = DAYS
    grid = cells.groupby(["weekday", "hour"])[num].sum()
    by_zone = ratios(cells.groupby("zone")[num].sum())
    by_zone = by_zone[by_zone["trips"] >= MIN_ZONE_TRIPS].join(lookup[["Borough", "Zone"]])
    by_boro = ratios(cells.join(lookup["Borough"], on="zone").groupby("Borough")[num].sum())
    by_boro = by_boro[by_boro["trips"] >= MIN_ZONE_TRIPS]

    share = total["driver_pay"] / total["fare"]
    out = {
        "trips_used": int(total["trips"]),
        "fare_per_mile": round(total["fare"] / total["miles"], 3),
        "avg_fare": round(total["fare"] / total["trips"], 2),
        "avg_miles": round(total["miles"] / total["trips"], 2),
        "avg_driver_pay": round(total["driver_pay"] / total["trips"], 2),
        "driver_share": round(share, 4),
        "platform_margin": round(1 - share, 4),
        "total_fare_musd": round(total["fare"] / 1e6, 1),
        "total_driver_pay_musd": round(total["driver_pay"] / 1e6, 1),
        "platform_margin_musd": round((total["fare"] - total["driver_pay"]) / 1e6, 1),
        "fare_cut_if_no_commission_pct": round((1 - share) * 100, 1),
        "platform_margin_per_trip": round((total["fare"] - total["driver_pay"]) / total["trips"], 2),
        "driver_pay_rise_if_all_fare_to_driver_pct": round((1 / share - 1) * 100, 1),
        "share_trips_driver_pay_above_fare": round(counts["driver_pay_above_fare"] / counts["pricing_valid"], 4),
        "by_hour": by_hour.round(3).reset_index().to_dict("records"),
        "by_weekday": by_day.round(3).reset_index(names="weekday").to_dict("records"),
        "by_borough": by_boro.round(3).reset_index().to_dict("records"),
        "zones_most_expensive": by_zone.nlargest(5, "fare_per_mile").round(3).reset_index().to_dict("records"),
        "zones_cheapest": by_zone.nsmallest(5, "fare_per_mile").round(3).reset_index().to_dict("records"),
        "zones_lowest_driver_share": by_zone.nsmallest(5, "driver_share").round(3).reset_index().to_dict("records"),
        "zones_highest_driver_share": by_zone.nlargest(5, "driver_share").round(3).reset_index().to_dict("records"),
    }
    by_zone.round(4).to_csv(RESULTS / "pricing_by_zone.csv")
    out['zone_corr_price_vs_driver_share'] = round(float(by_zone['fare_per_mile'].corr(by_zone['driver_share'])), 3)
    json.dump(out, open(RESULTS / "pricing.json", "w"), indent=2)
    plot(by_zone, grid, share)
    return out


def plot(by_zone, grid, share):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    fpm = (grid["fare"] / grid["miles"]).unstack("hour")
    im = ax[0].imshow(fpm, aspect="auto", cmap="YlOrRd")
    ax[0].set_yticks(range(7), DAYS)
    ax[0].set_xticks(range(0, 24, 3))
    ax[0].set_xlabel("hour of day")
    ax[0].set_title("Fare per mile ($) by weekday and hour")
    fig.colorbar(im, ax=ax[0], fraction=0.046)

    colours = {"Manhattan": "#c0504d", "Brooklyn": "#2f6ea5", "Queens": "#6aa84f", "Bronx": "#e69138",
               "Staten Island": "#8e7cc3"}
    for boro, c in colours.items():
        z = by_zone[by_zone["Borough"] == boro]
        ax[1].scatter(z["fare_per_mile"], z["driver_share"] * 100, s=z["trips"] / 12_000, color=c, alpha=0.6,
                      lw=0, label=boro)
    ax[1].axhline(100, color="black", lw=0.6, ls=":")
    ax[1].set_xlabel("fare per mile ($)")
    ax[1].set_ylabel("driver share of fare (%)")
    ax[1].set_title("Pickup zones: dearer zones pass on less")
    leg = ax[1].legend(frameon=False, fontsize=8)
    for h in leg.legend_handles:
        h.set_sizes([30])

    dshare = (grid["driver_pay"] / grid["fare"]).unstack("hour") * 100
    im = ax[2].imshow(dshare, aspect="auto", cmap="Blues")
    ax[2].set_yticks(range(7), DAYS)
    ax[2].set_xticks(range(0, 24, 3))
    ax[2].set_xlabel("hour of day")
    ax[2].set_title(f"Driver share of fare (%), overall {share:.1%}")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    plt.tight_layout()
    plt.savefig(FIGURES / "03_pricing_by_time.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    r = analyse()
    print({k: v for k, v in r.items() if not isinstance(v, list)})
