# Interview notes

## What I did, in plain English
I took every Uber and Lyft trip in New York City for January to March 2025, which is 60,282,006 trips, and asked three questions: where and when do people want rides, can the next hour be predicted, and where does the fare go.

1. **Loading.** The files have 25 columns and I needed 7. PyArrow reads only those columns, one month at a time, so the work fits in a laptop's memory.
2. **Hourly demand.** I counted trips per pickup zone and hour. I filled in hours with zero trips, because "no trips" is real information and a model needs to see it. That gives 263 zones × 2,159 hours.
3. **Speed.** I wrote the counting step twice: a normal Python loop and a NumPy version. On one million trips the loop takes 1.20 seconds and NumPy takes 0.026 seconds, about 46 times faster. I checked that both give exactly the same counts.
4. **Forecasting.** For each zone and hour I predicted the number of trips from the hour, the weekday, and demand 1 hour, 24 hours and 168 hours earlier. I compared three methods: "same hour last week", Ridge regression and gradient boosting. Gradient boosting was best, with an error of 12.07 trips against 15.56 for the baseline, which is 22.4% lower.
5. **Pricing.** Riders pay $5.19 per mile on average. It is highest at 17:00 and in Manhattan. Drivers receive 75.6% of the base fare, and the platforms keep 24.4%, about $6.30 per trip.
6. **Maps.** I drew maps of demand at night, morning, afternoon and evening. Nightlife areas lead at night and the airports lead for the rest of the day.

**Why it matters.** A platform needs the forecast to know where drivers should be in the next hour. The pricing part shows how much room a 0% commission platform has: it could cut fares by up to 24.4% or raise driver pay by up to 32.2%, but it must replace about $6.30 of income per trip in another way.

## Five likely questions

**1. Why did you use TimeSeriesSplit and not a normal random split?**
A random split would train on hours that come after the test hours, and with lag features the model would see the future. TimeSeriesSplit always tests on a later period than it trains on, which is how the model would be used in practice. I split by hour, so all zones for one hour are on the same side.

**2. Why is "same hour last week" a fair baseline?**
Demand repeats weekly, so it is a strong and free forecast. If a model cannot beat it, the model adds nothing. Here Ridge beat it by 6.8% and gradient boosting by 22.4%. The main gain comes from the 1-hour lag, which tells the model whether today is busier or quieter than normal.

**3. How did you handle 60 million rows on a laptop?**
Three ways. I read only 7 of 25 columns. I processed one month at a time and kept only the aggregated tables. I used vectorised operations, never row loops. The whole aggregation of 60 million trips takes about 11 seconds.

**4. What does "driver share of 75.6%" mean exactly, and what are its limits?**
It is total driver pay divided by total base passenger fare. The base fare excludes tolls, taxes, surcharges and tips. So 24.4% is the platforms' gross margin on the fare before their own costs, such as insurance. It is not profit. It also varies a lot: about 63% in Midtown and 83% in the Bronx, and on 10.6% of trips the driver was paid more than the fare.

**5. What would you do next?**
Add weather, holidays and events to the forecast. Tune the model and try a count-based loss, because demand is a count. Evaluate by zone, because errors in busy zones matter more for dispatch. Use a full year to see seasons. For pricing, compare zones at the same trip length.
