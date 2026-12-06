# Ride-Hailing Demand Forecasting and Pricing Analysis

Three months of New York City Uber and Lyft trips (**60,282,006 trips**, January to March 2025) are turned into hourly demand for each of the 263 taxi zones. The project then forecasts next-hour demand, measures what riders pay per mile, and works out how much of each fare reaches the driver.

**Tools:** Python 3.11 · PyArrow · pandas · NumPy · scikit-learn · GeoPandas · Matplotlib

## Questions
1. How well can next-hour demand in each zone be forecast, and how much better is a model than "same hour last week"?
2. How does the price per mile change by hour, weekday and zone?
3. What share of the fare is paid to the driver, and what would a 0% commission platform have to change?

## Data
- **Source:** [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), High Volume For-Hire Vehicle (HVFHV) trip records, plus the TLC taxi zone shapefile and lookup table.
- **Period:** 1 January to 31 March 2025.
- **Size:** 60,282,006 trips in three Parquet files (about 1.45 GB).
- **Columns read:** `pickup_datetime`, `PULocationID`, `DOLocationID`, `trip_miles`, `trip_time`, `base_passenger_fare`, `driver_pay`. The other 18 columns are never loaded.

The data is not stored in this repository. `src/download.py` fetches it.

## Results

| | |
|---|---|
| Trips loaded | 60,282,006 (Jan 20,405,666 · Feb 19,339,461 · Mar 20,536,879) |
| Hourly demand table | 263 zones × 2,159 hours = 567,817 rows |
| Best forecast model | HistGradientBoosting, MAE 12.07 trips per zone-hour |
| Improvement over the seasonal baseline | **22.4%** lower MAE |
| Loop vs vectorised aggregation | **about 46× faster** (1.20 s → 0.026 s on 1 million trips) |
| Average fare per mile | $5.19 |
| Driver share of base fare | **75.6%** (platforms keep 24.4%, about $6.30 per trip) |

### Demand hot spots
![Demand hot spots](figures/01_demand_hotspots.png)

- City-wide demand runs from about 13,500 pickups per hour at night to about 35,800 in the evening.
- At night the busiest zones are nightlife areas: East Village, Lower East Side and Bushwick.
- From the morning onwards the two airports lead. LaGuardia averages 815 pickups per hour in the evening and JFK 749.

### Forecasting next-hour demand

| Model | MAE (trips per zone-hour) | Change vs baseline |
|---|---|---|
| Seasonal baseline (same hour last week) | 15.56 | – |
| Ridge regression | 14.50 | −6.8% |
| HistGradientBoosting | **12.07** | **−22.4%** |

MAE is the mean over five time-ordered folds. The average zone-hour has 107 trips.

![Forecast models](figures/02_forecast_models.png)

- Gradient boosting beats the baseline in all five folds (11.6 to 12.6 against 14.6 to 16.7).
- Ridge is worse than the baseline in the first fold, where it has only two weeks of training data, and better in the other four.
- The gain comes mostly from the 1-hour lag. Last week's value cannot see that today is unusually busy or quiet; the previous hour can.

### Pricing and driver share
![Pricing by time](figures/03_pricing_by_time.png)

- **By hour:** fare per mile is lowest around 05:00 ($4.34) and highest at 17:00 ($5.79). Early-morning trips are long and fast; rush-hour trips are short and slow.
- **By weekday:** Thursday is the most expensive day ($5.44 per mile) and Sunday the cheapest ($4.78).
- **By zone:** Manhattan pickups cost $5.92 per mile against $4.36 in Queens. SoHo is the most expensive zone ($7.47) and JFK Airport one of the cheapest ($3.71), because airport trips are long.
- The dark cell on Wednesday at 01:00 is New Year's Day, which fell on a Wednesday.

![Pricing by zone](figures/04_pricing_by_zone.png)

**Driver share.** Across 59.4 million usable trips, riders paid $1,537.5M in base fares and drivers received $1,162.9M. That is 75.6% to drivers and 24.4% ($374.6M) kept by the platforms.

The share is not even. In zones where the price per mile is high, drivers get a smaller share (correlation −0.78 across 248 zones). Midtown Center pays drivers 63% of the fare; the Bronx as a whole pays 83%. On 10.6% of trips the driver was paid more than the rider's base fare, so those trips are funded by the margin on other trips.

**What this means for a 0% commission platform.** A platform that takes no cut of the fare has the 24.4% margin to hand back. It could do one of these, or a mix:

- cut rider fares by up to 24.4% and pay drivers the same as today;
- keep fares the same and raise driver pay by up to 32.2%.

Two things follow from the data:

1. The platform still has costs, so it needs another income, such as a fixed driver subscription. The margin it replaces is about $6.30 per trip.
2. A 0% model cannot cross-subsidise. Today, high-margin Manhattan trips help pay for the 10.6% of trips where driver pay is above the fare. With no commission, fares on those trips would have to rise or driver pay would have to fall.

## Method
1. **Load** (`src/prepare.py`). PyArrow reads seven columns, one month at a time.
2. **Aggregate.** Trips are counted per pickup zone and hour, and zero-trip hours are filled in. 02:00 on 9 March is left out, because the clocks went forward and that hour does not exist.
3. **Optimise** (`src/optimise.py`). The counting step is written as a plain Python loop and as a NumPy version. Both run on the same one million trips and must return identical counts.
4. **Forecast** (`src/forecast.py`). Features are hour, weekday, and demand 1, 24 and 168 hours earlier in the same zone. One model is fitted across all zones. `TimeSeriesSplit` with five folds splits by hour, so every test fold (about two weeks) is later than its training data.
5. **Price** (`src/pricing.py`). Fare per mile is total fare divided by total miles. Driver share is total `driver_pay` divided by total `base_passenger_fare`. Trips under 0.5 miles, under one minute, or with a non-positive fare or driver pay are left out (1.4% of trips).
6. **Map** (`src/maps.py`). GeoPandas choropleths of average pickups per hour in four parts of the day, and of price and driver share by zone.

## Limitations
- Three winter months only. There is no summer, no full year, and New Year's Day is in the sample.
- The forecast uses only past demand and the clock. Weather, events and holidays are not included.
- One model is fitted for all zones, and its settings were not tuned.
- The gradient boosting result changes slightly between runs (MAE 12.06 to 12.07), and the timing changes with the machine (43× to 48× in repeated runs).
- `base_passenger_fare` excludes tolls, taxes, surcharges and tips, and `driver_pay` excludes tolls and tips. The 24.4% is the platforms' gross margin on the base fare, before their own costs such as insurance. It is not profit.
- Prices are by pickup zone and are not adjusted for trip length or traffic speed, so airport zones look cheap per mile.
- Two zones had no pickups (Governor's Island/Ellis Island/Liberty Island), and 2,287 trips had an unknown or outside-NYC pickup zone.

## How to run
Python 3.11 is needed, plus about 1.5 GB of disk space and 8 GB of memory.

```bash
pip install -r requirements.txt
python src/run_pipeline.py
```

This downloads the data to `data/raw/`, runs every step, and writes `figures/` and `results/`. On a laptop it takes a few minutes after the download. The same steps with tables and charts are in [`notebooks/ride_hailing_analysis.ipynb`](notebooks/ride_hailing_analysis.ipynb).

## Structure
```
data/        raw and processed data (git-ignored)
notebooks/   ride_hailing_analysis.ipynb, the executed walkthrough
src/         config, download, prepare, optimise, forecast, pricing, maps, run_pipeline
figures/     the four charts above
results/     the numbers behind this README, as JSON and CSV
```
