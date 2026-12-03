City Bike-Sharing Demand Analysis & Fleet Sizing Case Study
Executive Summary & Final Recommendation
Recommendation: Prioritize targeted pre-peak rebalancing over immediately buying more bikes.
Rider complaints about empty docks alongside unused bikes sitting across the city are driven primarily by sharp rush-hour imbalance, not a city-wide shortage of bicycles. On working days, demand spikes sharply at 8:00 AM (477.0 rentals/hr) and 5:00–6:00 PM (525.3 and 492.2 rentals/hr) as commuters flow into business districts, leaving origin zones empty and destination zones full.
Using our Q4 2012 out-of-time demand model (HistGradientBoosting) and a 95th-percentile (P95) peak safety buffer (899.2 rentals/hr during working-day peak hours):
* Without Active Rebalancing ( trips/bike/hr, +15% maintenance reserve): 828 active bikes needed.
* With Pre-Peak Rebalancing ( trips/bike/hr, +15% maintenance reserve): 518 active bikes needed.
* Impact: Improving peak bike circulation via pre-peak rebalancing unlocks 310 bikes of effective capacity (-37.4%) without capital expenditure. New bike purchases should only be approved if high-demand zones remain saturated after rebalancing is deployed.
________________


1. Repository & Code Structure
Place day.csv and hour.csv in the root folder alongside the four analysis scripts:
   * bike_sharing_eda_3.py — Data quality checks, consistency/rollup verification, summary statistics, extreme shock detection, and hourly demand visualization.
   * feature_engineering_3.py — Sensor anomaly cleanup, denormalized weather comfort features, cyclical time encodings, rush-hour indicators, and historical demand lags.
   * Experimental Analysis_3.py — Statistical power / Minimum Detectable Effect (MDE) calculation and two-arm pilot comparison helper.
   * demand_and_fleet_model_3.py — Chronological train/test benchmarking (Seasonal Naive, Ridge, Random Forest, HistGradientBoosting), P90/P95 quantile forecasting, and fleet-sizing scenario calculations.
________________


2. Data Quality Checks & Exploratory Findings
   * Completeness & Rollup Integrity: day.csv (731 days, 16 columns) and hour.csv (17,379 hours, 17 columns) contain zero NaN cells and zero duplicate instant or (dteday, hr) keys. Every row satisfies cnt = casual + registered, and hourly counts sum exactly to daily totals across all 731 days.
   * Incomplete Hourly Logs: 76 out of 731 days have fewer than 24 hourly records (reflecting maintenance or weather closures rather than zero-demand hours).
   * Weather & Shock Anomalies:
   * 22 hourly rows on 2011-03-10 record hum = 0.0 (sensor glitch), which we replace via linear interpolation.
   * Extreme weather shocks such as Hurricane Sandy (2012-10-29, cnt = 22) are identified and excluded when sizing normal operating fleet requirements.
   * Growth & Rider Segmentation:
   * Average daily rentals grew 64.4% from 3,405.8/day in 2011 (yr = 0) to 5,599.9/day in 2012 (yr = 1).
   * Working days (4,584.8/day) are dominated by registered commuters (3,978.2/day vs. 606.6 casual), whereas non-working days (4,330.2/day) see casual leisure ridership more than double (1,371.1/day vs. 2,959.0 registered).
________________


3. Feature Engineering Summary
To help models capture periodic time patterns, physical weather comfort, and historical momentum without target leakage:
   * Weather & Thermal Comfort: Denormalized temp ($\times 41\,^\circ\text{C}$), atemp ($\times 50\,^\circ\text{C}$), hum ($\times 100\%$), and windspeed ($\times 67\text{ km/h}$), plus Thom's discomfort_index and is_ideal_weather.
   * Cyclical Clock & Regime Indicators: Sine/cosine encodings for hour (hr_sin, hr_cos), month (mnth_sin, mnth_cos), and day of week (dow_sin, dow_cos), plus is_commute_peak (working days 7–9 AM and 5–7 PM) and is_leisure_peak (non-working days 10 AM–5 PM).
   * Historical Demand Lags: cnt_lag_1h, cnt_lag_2h, cnt_lag_24h, cnt_lag_168h (same hour 7 days ago), rolling averages (cnt_roll_3h_mean, cnt_roll_24h_mean), and lagged previous-day skewness (prev_day_peak_to_mean, prev_day_casual_share).
________________


4. Hypothesis & Experimental Design
   * Testable Hypothesis (): Working-day peak stockouts are driven primarily by directional commuter imbalance rather than insufficient total fleet size; moving existing idle bikes to high-demand commuter origins before morning (7:00 AM) and evening (5:00 PM) rush hours will significantly increase completed peak-hour rentals per dollar compared to business-as-usual operations.
   * Pilot Design: Run a 2- to 4-week two-arm comparison comparing Treatment (pre-peak rebalancing before rush hours) against Control (standard operations) during working-day peak windows (7–9 AM, 5–7 PM), tracking completed peak rentals (cnt) and station stockout logs.
   * Statistical Power Check (n_per_arm = 200, , $\text{power} = 80\%$): Against the working-day peak baseline (mean = 396.01 rentals/hr, std = 206.70), the Minimum Detectable Effect (MDE) is 57.91 rentals/hr (14.62%). Longer pilot duration or weather/baseline covariate adjustment can detect smaller lifts (e.g., 7%–10%).
________________


5. Model Evaluation & Fleet-Sizing Results (Q4 2012 Holdout)
Models were trained chronologically on Jan 2011 – Sep 2012 and evaluated out-of-time on Q4 2012 (Oct – Dec 2012):
Model
	Horizon
	MAE (rentals/hr)
	RMSE (rentals/hr)
	
	wMAPE
	Seasonal Naive (cnt_lag_168h)
	Baseline
	92.41
	156.79
	0.3951
	42.16%
	Ridge Regression
	Tactical (1h-Ahead)
	54.24
	79.69
	0.8437
	24.75%
	Random Forest
	Tactical (1h-Ahead)
	30.88
	54.71
	0.9263
	14.09%
	HistGradientBoosting (Mean)
	Tactical (1h-Ahead)
	27.33
	43.96
	0.9525
	12.47%
	HistGradientBoosting (Mean)
	Planning (24h-Ahead)
	42.84
	67.97
	0.8863
	19.54%
	Fleet-Sizing Scenario Table (Q4 2012 Working-Day Peaks: 8 AM, 5 PM, 6 PM)
$$\text{Required Fleet} = \left\lceil \frac{\text{95th-Percentile Peak Demand}}{\text{Effective Trips per Bike per Hour}} \times 1.15 \right\rceil$$
Planning Buffer
	95th Peak Demand
	Fleet (No Rebalancing, )
	Fleet (With Rebalancing, )
	Bikes Saved
	Expected Demand (Mean)
	840.7/hr
	774 bikes
	484 bikes
	290 (-37.5%)
	90th Percentile Buffer (P90)
	884.1/hr
	814 bikes
	509 bikes
	305 (-37.5%)
	95th Percentile Buffer (P95)
	899.2/hr
	828 bikes
	518 bikes
	310 (-37.4%)
	________________


6. Key Assumptions & Data Limitations
      1. Completed Rentals vs. Unmet Demand: hour.csv and day.csv log completed trips (cnt = casual + registered), not station-level dock counts, idle bike locations, or failed unlock attempts. Production deployment should instrument station empty/full timestamps.
      2. Operational Parameters: Peak bike turnover rates ( unrebalanced vs.  rebalanced) and the 15% maintenance reserve are planning assumptions to be calibrated during the rebalancing pilot.
________________



