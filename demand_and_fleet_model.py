import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feature_engineering import build_features


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, label: str) -> np.ndarray:
    y_pred = np.clip(y_pred, 0, None)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    wmape = np.sum(np.abs(y_true - y_pred)) / np.sum(y_true) * 100.0
    print(f"{label:42s} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f} | R2: {r2:.4f} | wMAPE: {wmape:5.2f}%")
    return y_pred


def estimate_required_fleet(
    hourly_demand: float,
    effective_turnover_per_bike_hr: float,
    maintenance_reserve_pct: float = 0.15,
) -> int:
    """
    Translates hourly rental demand into required total active fleet size:
        Required Fleet = ceil((Hourly Demand / Effective Trips per Bike per Hour) * (1 + Reserve))
    """
    base_bikes = hourly_demand / effective_turnover_per_bike_hr
    return int(np.ceil(base_bikes * (1.0 + maintenance_reserve_pct)))


def main():
    obs = build_features("hour.csv", "day.csv")
    model_df = obs.dropna(subset=["cnt_lag_168h"]).copy()

    # Chronological Holdout Split: Train = Jan 2011–Sep 2012, Test = Q4 2012 (Oct–Dec 2012)
    split_date = pd.Timestamp("2012-10-01")
    train = model_df[model_df["dteday"] < split_date].copy()
    test = model_df[model_df["dteday"] >= split_date].copy()

    tactical_features = [
        "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit",
        "temp_c", "atemp_c", "hum_pct", "wind_kmh", "temp_feel_gap", "discomfort_index", "is_ideal_weather",
        "is_zero_hum_anomaly", "is_zero_wind",
        "hr_sin", "hr_cos", "mnth_sin", "mnth_cos", "dow_sin", "dow_cos",
        "is_commute_peak", "is_am_commute", "is_pm_commute", "is_leisure_peak", "is_night_low",
        "cnt_lag_1h", "cnt_lag_2h", "cnt_lag_24h", "cnt_lag_168h",
        "cnt_roll_3h_mean", "cnt_roll_24h_mean",
        "prev_day_peak_to_mean", "prev_day_casual_share",
    ]
    planning_features = [
        f for f in tactical_features if f not in ["cnt_lag_1h", "cnt_lag_2h", "cnt_roll_3h_mean"]
    ]

    print("=== 1. OUT-OF-TIME DEMAND FORECASTING BENCHMARK (Q4 2012) ===")
    evaluate_predictions(test["cnt"], test["cnt_lag_168h"], "Baseline: Seasonal Naive (Lag 168h)")

    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(train[tactical_features], train["cnt"])
    evaluate_predictions(test["cnt"], ridge.predict(test[tactical_features]), "Ridge Regression (Tactical 1h-Ahead)")

    rf = RandomForestRegressor(n_estimators=200, max_depth=16, min_samples_leaf=3, random_state=42, n_jobs=-1)
    rf.fit(train[tactical_features].fillna(-1), train["cnt"])
    evaluate_predictions(test["cnt"], rf.predict(test[tactical_features].fillna(-1)), "Random Forest (Tactical 1h-Ahead)")

    hgb_tactical = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=42
    )
    hgb_tactical.fit(train[tactical_features], train["cnt"])
    evaluate_predictions(test["cnt"], hgb_tactical.predict(test[tactical_features]), "HistGradientBoosting (Tactical 1h-Ahead)")

    hgb_plan = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=42
    )
    hgb_plan.fit(train[planning_features], train["cnt"])
    test["pred_mean"] = evaluate_predictions(
        test["cnt"], hgb_plan.predict(test[planning_features]), "HistGradientBoosting (24h-Ahead Planning)"
    )

    # Quantile Models (P90 & P95) to prevent peak stockouts
    hgb_p90 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.90, max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=42
    )
    hgb_p90.fit(train[planning_features], train["cnt"])
    test["pred_p90"] = np.clip(hgb_p90.predict(test[planning_features]), 0, None)

    hgb_p95 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.95, max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=42
    )
    hgb_p95.fit(train[planning_features], train["cnt"])
    test["pred_p95"] = np.clip(hgb_p95.predict(test[planning_features]), 0, None)

    # Exclude Hurricane Sandy (Oct 29–30, 2012) for normal operating sizing
    normal_test = test[~test["dteday"].isin([pd.Timestamp("2012-10-29"), pd.Timestamp("2012-10-30")])]
    peak_test = normal_test[(normal_test["workingday"] == 1) & (normal_test["hr"].isin([8, 17, 18]))]

    print("\n=== 2. FLEET-SIZING SCENARIO TABLE (Q4 2012 WORKING-DAY PEAK HOURS) ===")
    for label, col in [
        ("Expected Demand (Mean)", "pred_mean"),
        ("90th Percentile Buffer (P90)", "pred_p90"),
        ("95th Percentile Buffer (P95)", "pred_p95"),
    ]:
        p95_peak_demand = np.percentile(peak_test[col], 95)
        fleet_no_rebal = estimate_required_fleet(p95_peak_demand, effective_turnover_per_bike_hr=1.25)
        fleet_with_rebal = estimate_required_fleet(p95_peak_demand, effective_turnover_per_bike_hr=2.00)
        print(
            f"{label:30s} | 95th Peak Demand: {p95_peak_demand:6.1f}/hr | "
            f"Fleet (No Rebal): {fleet_no_rebal:4d} | Fleet (With Rebal): {fleet_with_rebal:4d}"
        )


if __name__ == "__main__":
    main()