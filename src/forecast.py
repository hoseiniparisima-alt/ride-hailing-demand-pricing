"""Step 4: forecast next-hour demand for every zone.

Features, all known before the hour starts: hour of day, weekday, and demand
1, 24 and 168 hours earlier in the same zone. One model is fitted across all zones.
Validation is TimeSeriesSplit over the hours, so every test fold is later than its training data.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import FIGURES, PROCESSED, RAW, RESULTS, SEED, ZONE_LOOKUP

LAGS = [1, 24, 168]
FEATURES = ["hour", "weekday", "lag_1", "lag_24", "lag_168"]


def make_features(demand):
    """Lags are taken by clock time, so a missing hour gives a missing lag, not a shifted one."""
    wide = demand.pivot(index="hour_start", columns="zone", values="trips")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="h"))
    parts = {"trips": wide}
    parts.update({f"lag_{k}": wide.shift(k) for k in LAGS})
    df = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1).dropna().reset_index()
    df = df.rename(columns={"level_0": "hour_start"})
    df["hour"] = df["hour_start"].dt.hour
    df["weekday"] = df["hour_start"].dt.day_of_week
    return df.sort_values(["hour_start", "zone"]).reset_index(drop=True)


def models():
    ridge = make_pipeline(
        ColumnTransformer([("time", OneHotEncoder(handle_unknown="ignore"), ["hour", "weekday"]),
                           ("lags", StandardScaler(), ["lag_1", "lag_24", "lag_168"])]),
        Ridge(alpha=1.0))
    hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, categorical_features=[0, 1],
                                        random_state=SEED)
    return {"Ridge regression": ridge, "HistGradientBoosting": hgb}


def evaluate(n_splits=5):
    df = make_features(pd.read_parquet(PROCESSED / "hourly_demand.parquet"))
    hours = np.sort(df["hour_start"].unique())
    rows, last = [], None
    for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(hours), 1):
        train = df[df["hour_start"].isin(hours[tr])]
        test = df[df["hour_start"].isin(hours[te])]
        preds = {"Seasonal baseline (same hour last week)": test["lag_168"].to_numpy()}
        for name, model in models().items():
            model.fit(train[FEATURES], train["trips"])
            preds[name] = np.clip(model.predict(test[FEATURES]), 0, None)
        for name, p in preds.items():
            rows.append({"fold": fold, "model": name, "mae": mean_absolute_error(test["trips"], p),
                         "train_hours": len(tr), "test_hours": len(te),
                         "test_from": str(pd.Timestamp(hours[te][0])), "test_to": str(pd.Timestamp(hours[te][-1]))})
        last = test.assign(**{f"pred_{i}": p for i, p in enumerate(preds.values())}), list(preds)

    folds = pd.DataFrame(rows)
    table = (folds.groupby("model", sort=False)["mae"].agg(["mean", "std"])
                  .rename(columns={"mean": "mae", "std": "mae_std"}))
    base = table["mae"].iloc[0]
    table["improvement_pct"] = (1 - table["mae"] / base) * 100
    out = {"rows": len(df), "hours": len(hours), "zones": int(df["zone"].nunique()),
           "mean_trips_per_zone_hour": round(float(df["trips"].mean()), 2), "n_splits": n_splits,
           "models": table.round(3).reset_index().to_dict("records"),
           "folds": folds.round(3).to_dict("records")}
    json.dump(out, open(RESULTS / "forecast.json", "w"), indent=2)
    plot(table, last)
    return out


def plot(table, last):
    test, names = last
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.7]})
    short = ["Seasonal\nbaseline", "Ridge", "Hist\nGradientBoosting"]
    bars = ax[0].bar(short, table["mae"], yerr=table["mae_std"], capsize=4,
                     color=["#9a9a9a", "#2f6ea5", "#1b4a73"])
    for b, v in zip(bars, table["mae"]):
        ax[0].text(b.get_x() + b.get_width() / 2, 0.15, f"{v:.2f}", ha="center", color="white", weight="bold")
    ax[0].set_ylabel("MAE (trips per zone-hour)")
    ax[0].set_title("Mean absolute error, 5 time-ordered folds")

    busiest = test.groupby("zone")["trips"].sum().idxmax()
    z = test[test["zone"] == busiest].tail(168)
    ax[1].plot(z["hour_start"], z["trips"], color="black", lw=1.6, label="actual")
    ax[1].plot(z["hour_start"], z["pred_0"], color="#9a9a9a", lw=1, label="seasonal baseline")
    ax[1].plot(z["hour_start"], z["pred_2"], color="#c0504d", lw=1.2, label="HistGradientBoosting")
    name = pd.read_csv(RAW / ZONE_LOOKUP).set_index("LocationID").loc[busiest, "Zone"]
    ax[1].set_title(f"Last week of the data, busiest zone ({name})")
    ax[1].set_ylabel("pickups per hour")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURES / "02_forecast_models.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    r = evaluate()
    print(pd.DataFrame(r["models"]).to_string(index=False))
